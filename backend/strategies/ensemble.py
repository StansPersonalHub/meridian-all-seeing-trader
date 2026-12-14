"""Regime-Adaptive 7-Agent Quantitative Alpha Meta-Ensemble for Meridian v2.0 All-Seeing Eye.

Each agent produces an independent directional score in ``[-1.0, +1.0]`` and a
calibration confidence in ``[0.0, 1.0]``. The meta-ensemble combines all 7 votes
using regime-adaptive + AI-learned normalized effective weights:

    raw_weight_i = base_weight_i * regime_multiplier_i * ai_multiplier_i * (0.4 + 0.6 * confidence_i)
    weight_i     = raw_weight_i / sum(raw_weight)
    contrib_i    = weight_i * score_i * 100.0
    composite    = sum(contrib_i)  in [-100.0, +100.0]

Strictly zero-lookahead: evaluates solely on the candle history provided.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from backend.ai.adaptive_brain import MeridianAIBrain
from backend.config import CRYPTO_SYMBOLS, DEFAULT_STRATEGY_WEIGHTS
from backend.models import (
    AgentVote,
    BotConfig,
    Candle,
    CompositeSignal,
    MacroContext,
    MarketRegime,
    MarketTick,
    OrderBook,
    SignalAction,
    SymbolSentiment,
)
from backend.strategies.indicators import (
    adx,
    atr,
    bollinger_bands,
    ema,
    extract_ohlcv,
    keltner_channels,
    latest_finite,
    macd,
    rsi,
    vwap,
)
from backend.strategies.kalman_regime import kalman_trend_filter
from backend.strategies.regime import classify_regime_from_indicators, get_regime_multipliers

AGENT_DISPLAY_NAMES: dict[str, str] = {
    "mtf_macro": "MTF & Macro Oculus",
    "trend": "Trend & Kalman Velocity",
    "mean_reversion": "Statistical Mean-Rev",
    "microstructure": "Orderbook Microstructure",
    "news_sentiment": "News & Catalyst NLP",
    "vol_breakout": "Volatility Breakout",
    "cross_asset": "Cross-Asset Lead-Lag",
    "options_flow": "Options Flow & IV Skew",
}

_NON_BTC_CRYPTO: frozenset[str] = frozenset(s for s in CRYPTO_SYMBOLS if s != "BTC-USD")


def _clip(val: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, val)))


class AlphaEnsemble:
    """Institutional 8-agent regime-adaptive + Kalman + Bayesian AI quantitative alpha meta-ensemble."""

    def __init__(self) -> None:
        self._default_brain = MeridianAIBrain()

    def evaluate(
        self,
        symbol: str,
        candles: list[Candle],
        tick: MarketTick | None = None,
        orderbook: OrderBook | None = None,
        sentiment: SymbolSentiment | None = None,
        btc_candles: list[Candle] | None = None,
        config: BotConfig | None = None,
        candles_15m: list[Candle] | None = None,
        candles_1h: list[Candle] | None = None,
        macro_context: MacroContext | None = None,
        ai_brain: MeridianAIBrain | None = None,
        record_ai_stats: bool = False,
        relative_strength: dict[str, Any] | None = None,
        options_flow: dict[str, Any] | None = None,
    ) -> CompositeSignal:
        """Evaluate all 8 alpha agents and synthesize an AI-gated attributed ``CompositeSignal``."""
        cfg = config if config is not None else BotConfig()

        if not candles:
            price = float(tick.price) if (tick is not None and tick.price > 0) else 0.0
            ts = float(tick.timestamp) if tick is not None else 0.0
            return self._neutral_signal(symbol, ts, price, cfg)

        _, highs, lows, closes, volumes = extract_ohlcv(candles)
        n = closes.size
        close_now = float(closes[-1])
        target_entry = float(tick.price) if (tick is not None and tick.price > 0) else close_now
        ts = float(tick.timestamp) if (tick is not None and tick.timestamp > 0) else float(candles[-1].timestamp)

        # Shared strictly-causal core indicators
        ema_9_arr = ema(closes, 9)
        ema_21_arr = ema(closes, 21)
        ema_55_arr = ema(closes, 55)
        rsi_14_arr = rsi(closes, 14)
        _, _, macd_hist = macd(closes, 12, 26, 9)
        atr_14_arr = atr(highs, lows, closes, 14)
        atr_7_arr = atr(highs, lows, closes, 7)
        atr_21_arr = atr(highs, lows, closes, 21)
        adx_14_arr = adx(highs, lows, closes, 14)
        bb_upper_arr, bb_mid_arr, bb_lower_arr = bollinger_bands(closes, 20, 2.0)
        kc_upper_arr, _, kc_lower_arr = keltner_channels(highs, lows, closes, 20, 1.5)
        vwap_arr = vwap(highs, lows, closes, volumes, window=60)

        ema_9_val = latest_finite(ema_9_arr, close_now)
        ema_21_val = latest_finite(ema_21_arr, close_now)
        ema_55_val = latest_finite(ema_55_arr, ema_21_val)
        rsi_14_val = latest_finite(rsi_14_arr, 50.0)
        atr_val = latest_finite(atr_14_arr, max(close_now * 0.005, 1e-6))
        atr_safe = max(atr_val, close_now * 1e-4, 1e-8)
        adx_14_val = latest_finite(adx_14_arr, 20.0)
        vwap_val = latest_finite(vwap_arr, close_now)
        bb_upper_val = latest_finite(bb_upper_arr, close_now * 1.01)
        bb_lower_val = latest_finite(bb_lower_arr, close_now * 0.99)
        bb_mid_val = latest_finite(bb_mid_arr, close_now)
        if np.isfinite(bb_mid_arr[-1]) and np.isfinite(bb_upper_arr[-1]):
            bb_std_20 = 0.5 * float(bb_upper_arr[-1] - bb_mid_arr[-1])
            z_sma_val = ((close_now - bb_mid_val) / bb_std_20) if bb_std_20 > 1e-12 else 0.0
        else:
            z_sma_val = 0.0

        # Market regime classification
        regime, regime_diag = classify_regime_from_indicators(
            closes=closes,
            ema_9=ema_9_arr,
            ema_21=ema_21_arr,
            ema_55=ema_55_arr,
            adx_14=adx_14_arr,
            atr_14=atr_14_arr,
        )
        regime_mults = get_regime_multipliers(regime)

        # Evaluate MTF & Macro Oculus (also computes htf_bias in [-1, +1])
        mtf_name, mtf_score, mtf_conf, mtf_rat, mtf_metrics, htf_bias = self._eval_mtf_macro(
            close_now=close_now,
            ema_21=ema_21_val,
            ema_55=ema_55_val,
            ema_21_arr=ema_21_arr,
            atr_safe=atr_safe,
            rsi_val=rsi_14_val,
            candles_15m=candles_15m,
            candles_1h=candles_1h,
            macro_context=macro_context,
        )

        # Strictly-causal 2-state Kalman Filter trend & velocity SNR
        kalman_diag = kalman_trend_filter(closes)

        # Evaluate all 8 independent quantitative alpha agents
        raw_votes: list[tuple[str, float, float, str, dict[str, Any]]] = [
            (mtf_name, mtf_score, mtf_conf, mtf_rat, mtf_metrics),
            self._eval_trend(
                close_now=close_now,
                ema_9=ema_9_val,
                ema_21=ema_21_val,
                ema_55=ema_55_val,
                atr_safe=atr_safe,
                macd_hist=macd_hist,
                adx_val=adx_14_val,
                kalman_diag=kalman_diag,
            ),
            self._eval_mean_reversion(
                close_now=close_now,
                vwap_val=vwap_val,
                atr_safe=atr_safe,
                z_sma=z_sma_val,
                rsi_val=rsi_14_val,
                bb_upper_arr=bb_upper_arr,
                bb_lower_arr=bb_lower_arr,
                kc_upper_arr=kc_upper_arr,
                kc_lower_arr=kc_lower_arr,
            ),
            self._eval_microstructure(
                highs=highs,
                lows=lows,
                closes=closes,
                volumes=volumes,
                tick=tick,
                orderbook=orderbook,
            ),
            self._eval_news_sentiment(
                sentiment=sentiment,
                ref_ts=ts,
            ),
            self._eval_vol_breakout(
                highs=highs,
                lows=lows,
                closes=closes,
                volumes=volumes,
                atr_safe=atr_safe,
                atr_7_arr=atr_7_arr,
                atr_21_arr=atr_21_arr,
            ),
            self._eval_cross_asset(
                symbol=symbol,
                closes=closes,
                btc_candles=btc_candles,
                relative_strength=relative_strength if getattr(cfg, "relative_strength_enabled", True) else None,
            ),
            self._eval_options_flow(
                symbol=symbol,
                options_flow=options_flow if getattr(cfg, "options_flow_enabled", True) else None,
            ),
        ]

        # Regime-adaptive + AI-learned confidence-weighted combination (zero-dilution on missing optional factors)
        raw_eff_weights: list[float] = []
        for agent_name, _score, conf, _rat, metrics in raw_votes:
            if agent_name == "options_flow" and not metrics.get("available", False):
                raw_eff_weights.append(0.0)
                continue
            base_w = max(
                0.0,
                float(cfg.strategy_weights.get(agent_name, DEFAULT_STRATEGY_WEIGHTS.get(agent_name, 0.10))),
            )
            reg_m = float(regime_mults.get(agent_name, 1.0))
            ai_m = float(ai_brain.get_multiplier(agent_name, regime)) if ai_brain is not None else 1.0
            eff = base_w * reg_m * ai_m * (0.4 + 0.6 * _clip(conf, 0.0, 1.0))
            raw_eff_weights.append(eff)

        total_w = sum(raw_eff_weights)
        if total_w <= 1e-12:
            norm_weights = [1.0 / len(raw_votes)] * len(raw_votes)
        else:
            norm_weights = [w / total_w for w in raw_eff_weights]

        agent_votes: list[AgentVote] = []
        composite_raw = 0.0
        weighted_conf = 0.0
        weighted_abs_score = 0.0

        for (agent_name, score, conf, rationale, key_metrics), norm_w in zip(raw_votes, norm_weights):
            s = _clip(score, -1.0, 1.0)
            c = _clip(conf, 0.0, 1.0)
            contrib = norm_w * s * 100.0
            composite_raw += contrib
            weighted_conf += norm_w * c
            weighted_abs_score += norm_w * abs(s)

            agent_votes.append(
                AgentVote(
                    agent_name=agent_name,
                    display_name=AGENT_DISPLAY_NAMES[agent_name],
                    score=round(s, 4),
                    confidence=round(c, 4),
                    weight=round(norm_w, 4),
                    weighted_contribution=round(contrib, 3),
                    rationale=rationale,
                    key_metrics=key_metrics,
                )
            )

        composite_score = round(_clip(composite_raw, -100.0, 100.0), 3)
        consensus = abs(composite_raw / 100.0) / max(weighted_abs_score, 1e-6)
        composite_confidence = round(
            _clip(0.65 * weighted_conf + 0.35 * consensus * min(1.0, abs(composite_score) / 35.0), 0.05, 0.99),
            4,
        )

        # Action threshold mapping
        entry_th = float(cfg.entry_threshold)
        strong_th = max(45.0, entry_th)
        if composite_score >= strong_th:
            action: SignalAction = "STRONG_BUY"
        elif composite_score >= entry_th:
            action = "BUY"
        elif composite_score <= -strong_th:
            action = "STRONG_SELL"
        elif composite_score <= -entry_th:
            action = "SELL"
        else:
            action = "HOLD"

        # ATR-calibrated Stop Loss & Take Profit with institutional minimum floors
        sl_dist = max(atr_val * float(cfg.atr_stop_multiplier), target_entry * 0.0035)
        tp_dist = max(atr_val * float(cfg.atr_tp_multiplier), target_entry * 0.0070, sl_dist * 1.2)
        if composite_score < 0.0:
            stop_loss = target_entry + sl_dist
            take_profit = max(target_entry * 0.05, target_entry - tp_dist)
        else:
            stop_loss = max(target_entry * 0.05, target_entry - sl_dist)
            take_profit = target_entry + tp_dist

        # Crisp institutional rationale summarizing regime + top 2 contributing agents
        top_agents = sorted(agent_votes, key=lambda a: abs(a.weighted_contribution), reverse=True)[:2]
        top_desc = " and ".join(
            f"{a.display_name} ({a.weighted_contribution:+.1f})" for a in top_agents
        )
        rationale = (
            f"{regime} regime (ADX {regime_diag['adx_14']:.1f}, H={regime_diag['hurst']:.2f}, "
            f"HTF {htf_bias:+.2f}, score {composite_score:+.1f}): led by {top_desc}."
        )

        signal = CompositeSignal(
            symbol=symbol,
            timestamp=ts,
            regime=regime,
            composite_score=composite_score,
            confidence=composite_confidence,
            action=action,
            target_entry=round(target_entry, 6),
            stop_loss=round(stop_loss, 6),
            take_profit=round(take_profit, 6),
            atr=round(atr_val, 6),
            rsi_14=round(rsi_14_val, 3),
            ema_9=round(ema_9_val, 6),
            ema_21=round(ema_21_val, 6),
            ema_55=round(ema_55_val, 6),
            vwap=round(vwap_val, 6),
            adx_14=round(adx_14_val, 3),
            bb_upper=round(bb_upper_val, 6),
            bb_lower=round(bb_lower_val, 6),
            htf_bias=round(htf_bias, 4),
            agents=agent_votes,
            rationale=rationale,
        )

        # Expected-Value & MTF Confluence Trade Gate
        gate_brain = ai_brain if ai_brain is not None else self._default_brain
        verdict, ev_bps, thesis = gate_brain.evaluate_trade_gate(
            signal=signal,
            orderbook=orderbook,
            config=cfg,
            record_stats=bool(record_ai_stats and ai_brain is not None),
        )
        signal.ai_verdict = verdict
        signal.expected_edge_bps = ev_bps
        signal.ai_thesis = thesis

        return signal

    # ------------------------------------------------------------------
    # Agent 7: MTF & Macro Oculus (1h + 15m Trend Alignment + Macro Breadth & F&G)
    # ------------------------------------------------------------------
    def _eval_mtf_macro(
        self,
        close_now: float,
        ema_21: float,
        ema_55: float,
        ema_21_arr: np.ndarray,
        atr_safe: float,
        rsi_val: float,
        candles_15m: list[Candle] | None,
        candles_1h: list[Candle] | None,
        macro_context: MacroContext | None,
    ) -> tuple[str, float, float, str, dict[str, Any], float]:
        has_1h = candles_1h is not None and len(candles_1h) >= 12
        has_15m = candles_15m is not None and len(candles_15m) >= 10

        trend_1h = 0.0
        if has_1h and candles_1h is not None:
            _, h1h, l1h, c1h, _ = extract_ohlcv(candles_1h)
            e9_1h_arr = ema(c1h, 9)
            e21_1h_arr = ema(c1h, 21)
            e55_1h_arr = ema(c1h, 55)
            atr_1h_arr = atr(h1h, l1h, c1h, 14)

            c1h_now = float(c1h[-1])
            atr_1h = max(latest_finite(atr_1h_arr, max(c1h_now * 0.006, 1e-6)), c1h_now * 1e-4, 1e-8)
            e9_1h = latest_finite(e9_1h_arr, c1h_now)
            e21_1h = latest_finite(e21_1h_arr, c1h_now)

            fast_1h = (e9_1h - e21_1h) / atr_1h
            if np.isfinite(e55_1h_arr[-1]):
                slow_1h = (e21_1h - float(e55_1h_arr[-1])) / atr_1h
            else:
                lb_1h = min(10, c1h.size - 1)
                if c1h.size > lb_1h and np.isfinite(e21_1h_arr[-1]) and np.isfinite(e21_1h_arr[-1 - lb_1h]):
                    slow_1h = float(e21_1h_arr[-1] - e21_1h_arr[-1 - lb_1h]) / atr_1h
                else:
                    slow_1h = float(c1h_now - c1h[-1 - lb_1h]) / (2.0 * atr_1h)

            px_1h = (c1h_now - e21_1h) / (2.0 * atr_1h)
            trend_1h = _clip(
                0.45 * math.tanh(fast_1h / 1.4)
                + 0.35 * math.tanh(slow_1h / 2.2)
                + 0.20 * math.tanh(px_1h),
                -1.0,
                1.0,
            )

        trend_15m = 0.0
        if has_15m and candles_15m is not None:
            _, h15, l15, c15, _ = extract_ohlcv(candles_15m)
            e9_15_arr = ema(c15, 9)
            e21_15_arr = ema(c15, 21)
            atr_15_arr = atr(h15, l15, c15, 14)

            c15_now = float(c15[-1])
            atr_15 = max(latest_finite(atr_15_arr, max(c15_now * 0.005, 1e-6)), c15_now * 1e-4, 1e-8)
            e9_15 = latest_finite(e9_15_arr, c15_now)
            e21_15 = latest_finite(e21_15_arr, c15_now)

            spread_15m = (e9_15 - e21_15) / atr_15
            lb_15 = min(3, c15.size - 1)
            if c15.size > lb_15 and np.isfinite(e21_15_arr[-1]) and np.isfinite(e21_15_arr[-1 - lb_15]):
                slope_15m = float(e21_15_arr[-1] - e21_15_arr[-1 - lb_15]) / atr_15
            else:
                slope_15m = float(c15_now - c15[-1 - lb_15]) / (1.5 * atr_15)

            trend_15m = _clip(
                0.55 * math.tanh(spread_15m / 1.4) + 0.45 * math.tanh(slope_15m / 1.1),
                -1.0,
                1.0,
            )

        # Synthesize HTF bias in [-1.0, +1.0]
        if has_1h and has_15m:
            htf_bias = _clip(0.62 * trend_1h + 0.38 * trend_15m, -1.0, 1.0)
        elif has_1h:
            htf_bias = _clip(trend_1h, -1.0, 1.0)
        elif has_15m:
            htf_bias = _clip(trend_15m, -1.0, 1.0)
        else:
            # Causal structural fallback from primary series slow EMA ribbon
            slow_spread = (ema_21 - ema_55) / atr_safe
            lb_p = min(8, ema_21_arr.size - 1)
            if lb_p > 0 and np.isfinite(ema_21_arr[-1]) and np.isfinite(ema_21_arr[-1 - lb_p]):
                slow_slope = float(ema_21_arr[-1] - ema_21_arr[-1 - lb_p]) / atr_safe
            else:
                slow_slope = (close_now - ema_55) / (2.0 * atr_safe)
            htf_bias = _clip(
                0.45 * math.tanh(slow_spread / 2.2) + 0.25 * math.tanh(slow_slope / 1.8),
                -0.65,
                0.65,
            )

        # Macro breadth & Fear & Greed contrarian guardrails
        breadth_pct: float | None = None
        fg_val: int | None = None
        fng_note = ""

        if macro_context is not None:
            breadth_pct = float(macro_context.crypto_breadth_pct)
            fg_val = int(macro_context.fear_greed_value)
            breadth_sig = _clip((breadth_pct - 50.0) / 35.0, -1.0, 1.0)

            if has_1h or has_15m:
                raw_score = 0.72 * htf_bias + 0.28 * breadth_sig
            else:
                raw_score = 0.45 * htf_bias + 0.55 * breadth_sig

            if fg_val < 20:
                # Extreme Fear: dampen chasing panic shorts & boost oversold bounces
                if raw_score < 0.0:
                    raw_score *= 0.55
                if rsi_val < 40.0:
                    raw_score += 0.32 * _clip((40.0 - rsi_val) / 20.0, 0.25, 1.0)
                fng_note = f", Extreme Fear ({fg_val}) bounce/short-damp"
            elif fg_val > 80:
                # Extreme Greed: dampen chasing vertical longs & allow exhaustion fade
                if raw_score > 0.0:
                    raw_score *= 0.55
                if rsi_val > 65.0:
                    raw_score -= 0.28 * _clip((rsi_val - 65.0) / 20.0, 0.25, 1.0)
                fng_note = f", Extreme Greed ({fg_val}) long-damp"
        else:
            raw_score = htf_bias

        score = _clip(raw_score, -1.0, 1.0)

        # Confidence scales with HTF/Macro data availability and multi-timeframe alignment
        if has_1h or has_15m or macro_context is not None:
            align_bonus = 0.16 if (has_1h and has_15m and trend_1h * trend_15m > 0.0) else 0.0
            data_base = (
                0.22
                + (0.22 if has_1h else 0.0)
                + (0.16 if has_15m else 0.0)
                + (0.10 if macro_context is not None else 0.0)
            )
            confidence = _clip(data_base + align_bonus + 0.18 * abs(score), 0.24, 0.94)
        else:
            confidence = _clip(0.18 + 0.24 * abs(score), 0.18, 0.44)

        tf_parts: list[str] = []
        if has_1h:
            tf_parts.append(f"1h {trend_1h:+.2f}")
        if has_15m:
            tf_parts.append(f"15m {trend_15m:+.2f}")
        if not tf_parts:
            tf_parts.append(f"structural EMA21/55 {htf_bias:+.2f}")
        if breadth_pct is not None and fg_val is not None:
            tf_parts.append(f"breadth {breadth_pct:.0f}%, F&G {fg_val}")

        rationale = f"MTF Oculus ({', '.join(tf_parts)}{fng_note}), HTF bias {htf_bias:+.2f}."
        key_metrics: dict[str, Any] = {
            "htf_bias": round(htf_bias, 4),
            "trend_1h": round(trend_1h, 4),
            "trend_15m": round(trend_15m, 4),
            "has_1h": has_1h,
            "has_15m": has_15m,
            "crypto_breadth_pct": round(breadth_pct, 1) if breadth_pct is not None else None,
            "fear_greed_value": fg_val,
        }
        return ("mtf_macro", score, confidence, rationale, key_metrics, htf_bias)

    # ------------------------------------------------------------------
    # Agent 1: Trend & Kalman Velocity
    # ------------------------------------------------------------------
    def _eval_trend(
        self,
        close_now: float,
        ema_9: float,
        ema_21: float,
        ema_55: float,
        atr_safe: float,
        macd_hist: np.ndarray,
        adx_val: float,
        kalman_diag: dict[str, float] | None = None,
    ) -> tuple[str, float, float, str, dict[str, Any]]:
        fast_spread = (ema_9 - ema_21) / atr_safe
        slow_spread = (ema_21 - ema_55) / atr_safe
        ribbon_sig = 0.55 * math.tanh(fast_spread / 1.5) + 0.45 * math.tanh(slow_spread / 2.5)

        hist_now = latest_finite(macd_hist, 0.0)
        hist_prev = hist_now
        if macd_hist.size >= 4 and np.isfinite(macd_hist[-4]):
            hist_prev = float(macd_hist[-4])
        elif macd_hist.size >= 2 and np.isfinite(macd_hist[-2]):
            hist_prev = float(macd_hist[-2])

        hist_norm = hist_now / atr_safe
        hist_slope = (hist_now - hist_prev) / atr_safe
        macd_sig = 0.65 * math.tanh(hist_norm * 2.5) + 0.35 * math.tanh(hist_slope * 3.0)

        price_vs_ema = math.tanh((close_now - ema_21) / (2.0 * atr_safe))

        k_sig = float((kalman_diag or {}).get("kalman_signal", 0.0))
        k_vel_z = float((kalman_diag or {}).get("velocity_z", 0.0))
        k_snr = float((kalman_diag or {}).get("trend_snr", 0.0))

        raw_score = 0.38 * ribbon_sig + 0.24 * macd_sig + 0.13 * price_vs_ema + 0.25 * k_sig
        adx_factor = _clip((adx_val - 12.0) / 28.0, 0.25, 1.15)
        score = _clip(raw_score * (0.70 + 0.35 * adx_factor), -1.0, 1.0)

        agreement = 1.0 if (ribbon_sig * macd_sig > 0.0 and ribbon_sig * k_sig >= 0.0) else 0.50
        confidence = _clip(
            0.26 + 0.38 * _clip(adx_val / 45.0, 0.0, 1.0) + 0.14 * k_snr + 0.20 * agreement * abs(raw_score),
            0.15,
            0.96,
        )

        if ema_9 > ema_21 > ema_55:
            ribbon_state = "bullish stack"
        elif ema_9 < ema_21 < ema_55:
            ribbon_state = "bearish stack"
        else:
            ribbon_state = "mixed ribbon"

        rationale = (
            f"EMA(9/21/55) {ribbon_state}, Kalman vel_z {k_vel_z:+.2f} (SNR {k_snr:.2f}), "
            f"MACD hist {hist_now:+.4f}, ADX {adx_val:.1f}."
        )
        return (
            "trend",
            score,
            confidence,
            rationale,
            {
                "ema_fast_spread_atr": round(fast_spread, 3),
                "ema_slow_spread_atr": round(slow_spread, 3),
                "macd_hist": round(hist_now, 5),
                "adx_14": round(adx_val, 2),
                "kalman_velocity_z": round(k_vel_z, 3),
                "kalman_snr": round(k_snr, 3),
            },
        )

    # ------------------------------------------------------------------
    # Agent 2: Statistical Mean Reversion
    # ------------------------------------------------------------------
    def _eval_mean_reversion(
        self,
        close_now: float,
        vwap_val: float,
        atr_safe: float,
        z_sma: float,
        rsi_val: float,
        bb_upper_arr: np.ndarray,
        bb_lower_arr: np.ndarray,
        kc_upper_arr: np.ndarray,
        kc_lower_arr: np.ndarray,
    ) -> tuple[str, float, float, str, dict[str, Any]]:
        bb_up = latest_finite(bb_upper_arr, close_now * 1.01)
        bb_lo = latest_finite(bb_lower_arr, close_now * 0.99)
        bb_width = max(bb_up - bb_lo, atr_safe * 0.5, 1e-8)
        bb_std = max(bb_width / 4.0, atr_safe * 0.4, 1e-8)

        z_vwap = (close_now - vwap_val) / bb_std
        pct_b = (close_now - bb_lo) / bb_width
        bb_dev = (pct_b - 0.5) * 2.0  # > +1 above upper band, < -1 below lower band
        rsi_dev = (rsi_val - 50.0) / 25.0  # > +0.8 overbought (>70), < -0.8 oversold (<30)

        # Keltner Squeeze detection & release awareness
        squeeze_now = False
        squeeze_release = False
        if (
            bb_upper_arr.size >= 4
            and np.isfinite(bb_upper_arr[-1])
            and np.isfinite(kc_upper_arr[-1])
            and np.isfinite(bb_lower_arr[-1])
            and np.isfinite(kc_lower_arr[-1])
        ):
            squeeze_now = bool(bb_upper_arr[-1] < kc_upper_arr[-1] and bb_lower_arr[-1] > kc_lower_arr[-1])
            if not squeeze_now:
                for back in (2, 3, 4):
                    if (
                        bb_upper_arr.size >= back
                        and np.isfinite(bb_upper_arr[-back])
                        and np.isfinite(kc_upper_arr[-back])
                        and bb_upper_arr[-back] < kc_upper_arr[-back]
                        and bb_lower_arr[-back] > kc_lower_arr[-back]
                    ):
                        squeeze_release = True
                        break

        z_term = -math.tanh((0.55 * z_sma + 0.45 * z_vwap) / 1.6)
        bb_term = -math.tanh(bb_dev * 1.1)
        rsi_term = -math.tanh(rsi_dev * 1.15)

        squeeze_damp = 0.45 if squeeze_release else 1.0
        score = _clip((0.40 * z_term + 0.30 * bb_term + 0.30 * rsi_term) * squeeze_damp, -1.0, 1.0)

        extremity = max(abs(z_sma) / 2.4, abs(rsi_val - 50.0) / 28.0, abs(bb_dev) / 1.4)
        confidence = _clip(
            (0.24 + 0.66 * _clip(extremity, 0.0, 1.0)) * (0.55 if squeeze_release else 1.0),
            0.15,
            0.95,
        )

        sq_note = " (Keltner squeeze release dampened)" if squeeze_release else (" (squeeze active)" if squeeze_now else "")
        rationale = (
            f"Z-SMA {z_sma:+.2f}, Z-VWAP {z_vwap:+.2f}, BB %B {pct_b:.2f}, RSI {rsi_val:.1f}{sq_note}."
        )
        return (
            "mean_reversion",
            score,
            confidence,
            rationale,
            {
                "zscore_20": round(z_sma, 3),
                "zscore_vwap": round(z_vwap, 3),
                "bb_pct_b": round(pct_b, 3),
                "rsi_14": round(rsi_val, 2),
                "keltner_squeeze_release": squeeze_release,
            },
        )

    # ------------------------------------------------------------------
    # Agent 3: Orderbook Microstructure (L2 live + OHLCV CLV/CMF proxy)
    # ------------------------------------------------------------------
    def _eval_microstructure(
        self,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        volumes: np.ndarray,
        tick: MarketTick | None,
        orderbook: OrderBook | None,
    ) -> tuple[str, float, float, str, dict[str, Any]]:
        cross_bps = (
            float(tick.cross_venue_spread_bps)
            if (tick is not None and tick.cross_venue_spread_bps is not None and np.isfinite(tick.cross_venue_spread_bps))
            else None
        )
        basis_sig = math.tanh(cross_bps / 12.0) if cross_bps is not None else 0.0

        has_l2 = (
            orderbook is not None
            and orderbook.mid_price > 0.0
            and (len(orderbook.bids) > 0 or len(orderbook.asks) > 0)
        )

        if has_l2 and orderbook is not None:
            obi = _clip(float(orderbook.imbalance), -1.0, 1.0)
            mid = float(orderbook.mid_price)

            # Stoikov micro-price skew at top-of-book
            if orderbook.bids and orderbook.asks:
                b_p = float(orderbook.bids[0].price)
                b_s = max(float(orderbook.bids[0].size), 0.0)
                a_p = float(orderbook.asks[0].price)
                a_s = max(float(orderbook.asks[0].size), 0.0)
                denom_sz = b_s + a_s
                if denom_sz > 1e-12:
                    micro_price = (b_p * a_s + a_p * b_s) / denom_sz
                    half_spread = max((a_p - b_p) * 0.5, mid * 1e-5)
                    micro_skew = _clip((micro_price - mid) / half_spread, -1.0, 1.0)
                else:
                    micro_skew = obi
            else:
                micro_skew = obi

            spread_bps = max(0.0, float(orderbook.spread_bps))
            spread_quality = _clip(1.0 - max(0.0, spread_bps - 3.0) / 45.0, 0.35, 1.0)

            if cross_bps is not None:
                raw = 0.50 * obi + 0.30 * micro_skew + 0.20 * basis_sig
            else:
                raw = 0.62 * obi + 0.38 * micro_skew

            score = _clip(raw * (0.75 + 0.25 * spread_quality), -1.0, 1.0)
            confidence = _clip((0.36 + 0.52 * abs(score)) * spread_quality, 0.20, 0.95)

            basis_str = f", cross-venue {cross_bps:+.1f}bps" if cross_bps is not None else ""
            rationale = (
                f"L2 OBI {obi:+.2f}, micro-price skew {micro_skew:+.2f}, spread {spread_bps:.1f}bps{basis_str}."
            )
            return (
                "microstructure",
                score,
                confidence,
                rationale,
                {
                    "source": "l2_orderbook",
                    "obi": round(obi, 4),
                    "micro_skew": round(micro_skew, 4),
                    "spread_bps": round(spread_bps, 2),
                    "cross_venue_bps": round(cross_bps, 2) if cross_bps is not None else None,
                },
            )

        # Fallback OHLCV microstructure proxy: Close-Location-Value (CLV) / Chaikin Money Flow
        win = min(10, closes.size)
        h_w = highs[-win:]
        l_w = lows[-win:]
        c_w = closes[-win:]
        v_w = np.maximum(volumes[-win:], 0.0)
        rng = h_w - l_w
        clv = np.where(rng > 1e-12, ((c_w - l_w) - (h_w - c_w)) / np.where(rng > 1e-12, rng, 1.0), 0.0)

        vol_sum = float(np.sum(v_w))
        if vol_sum > 1e-12:
            cmf = float(np.sum(clv * v_w) / vol_sum)
        else:
            cmf = float(np.mean(clv))
        clv_recent = float(np.mean(clv[-min(3, clv.size) :]))

        if cross_bps is not None:
            score = _clip(0.52 * cmf + 0.28 * clv_recent + 0.20 * basis_sig, -1.0, 1.0)
        else:
            score = _clip(0.65 * cmf + 0.35 * clv_recent, -1.0, 1.0)

        confidence = _clip(0.20 + 0.42 * abs(score), 0.16, 0.64)
        rationale = f"OHLCV CLV/CMF flow proxy {cmf:+.2f} (3-bar CLV {clv_recent:+.2f}, L2 book unavailable)."
        return (
            "microstructure",
            score,
            confidence,
            rationale,
            {
                "source": "ohlcv_clv_proxy",
                "cmf_10": round(cmf, 4),
                "clv_3": round(clv_recent, 4),
                "cross_venue_bps": round(cross_bps, 2) if cross_bps is not None else None,
            },
        )

    # ------------------------------------------------------------------
    # Agent 4: News & Catalyst NLP
    # ------------------------------------------------------------------
    def _eval_news_sentiment(
        self,
        sentiment: SymbolSentiment | None,
        ref_ts: float,
    ) -> tuple[str, float, float, str, dict[str, Any]]:
        if sentiment is None or sentiment.article_count <= 0:
            return (
                "news_sentiment",
                0.0,
                0.15,
                "No recent symbol news catalyst; neutral weighting.",
                {
                    "sentiment_score": 0.0,
                    "momentum": 0.0,
                    "article_count": 0,
                    "high_impact_count": 0,
                },
            )

        # Freshness decay if updated_at is populated and older than ref_ts
        freshness = 1.0
        if sentiment.updated_at > 0.0 and ref_ts > sentiment.updated_at:
            age_s = ref_ts - sentiment.updated_at
            # Half-life of 6 hours (21600s), floor 0.25
            freshness = max(0.25, math.exp(-math.log(2.0) * age_s / 21600.0))

        s_score = _clip(float(sentiment.score), -1.0, 1.0)
        s_mom = _clip(float(sentiment.momentum), -1.0, 1.0)
        burst_mult = 1.0 + min(0.35, 0.12 * max(0, int(sentiment.high_impact_count)))

        score = _clip((0.75 * s_score + 0.25 * s_mom) * burst_mult * freshness, -1.0, 1.0)

        count_factor = min(1.0, sentiment.article_count / 5.0)
        impact_boost = min(0.25, 0.10 * max(0, int(sentiment.high_impact_count)))
        confidence = _clip((0.25 + 0.45 * count_factor + impact_boost) * (0.40 + 0.60 * freshness), 0.15, 0.95)

        rationale = (
            f"NLP sentiment {s_score:+.2f} (mom {s_mom:+.2f}) across {sentiment.article_count} articles "
            f"({sentiment.high_impact_count} high-impact)."
        )
        return (
            "news_sentiment",
            score,
            confidence,
            rationale,
            {
                "sentiment_score": round(s_score, 4),
                "momentum": round(s_mom, 4),
                "article_count": int(sentiment.article_count),
                "high_impact_count": int(sentiment.high_impact_count),
                "freshness": round(freshness, 3),
            },
        )

    # ------------------------------------------------------------------
    # Agent 5: Volatility Breakout
    # ------------------------------------------------------------------
    def _eval_vol_breakout(
        self,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        volumes: np.ndarray,
        atr_safe: float,
        atr_7_arr: np.ndarray,
        atr_21_arr: np.ndarray,
    ) -> tuple[str, float, float, str, dict[str, Any]]:
        n = closes.size
        close_now = float(closes[-1])

        if n < 22:
            return (
                "vol_breakout",
                0.0,
                0.18,
                "Insufficient Donchian(20) history for breakout evaluation.",
                {
                    "donchian_pos": 0.0,
                    "vol_surge_ratio": 1.0,
                    "atr_expansion": 1.0,
                    "breakout_active": False,
                },
            )

        # Strictly compare current close against PRIOR bar's 20-bar Donchian channel
        prev_up = float(np.max(highs[n - 21 : n - 1]))
        prev_lo = float(np.min(lows[n - 21 : n - 1]))
        ch_width = max(prev_up - prev_lo, atr_safe, 1e-8)

        is_pierce = False
        if close_now > prev_up:
            is_pierce = True
            pierce = (close_now - prev_up) / atr_safe
            brk_score = _clip(0.55 + 0.45 * math.tanh(pierce), 0.55, 1.0)
            don_pos = 1.0 + min(1.0, pierce)
        elif close_now < prev_lo:
            is_pierce = True
            pierce = (prev_lo - close_now) / atr_safe
            brk_score = -_clip(0.55 + 0.45 * math.tanh(pierce), 0.55, 1.0)
            don_pos = -1.0 - min(1.0, pierce)
        else:
            don_pos = 2.0 * (close_now - prev_lo) / ch_width - 1.0  # [-1, +1]
            edge_excess = max(0.0, (abs(don_pos) - 0.55) / 0.45)
            brk_score = math.copysign(edge_excess * 0.55, don_pos) if edge_excess > 0.0 else 0.0

        # Volume surge confirmation vs prior 20-bar average volume
        prior_vols = volumes[max(0, n - 21) : n - 1]
        vol_sma = float(np.mean(prior_vols)) if prior_vols.size > 0 else 0.0
        vol_ratio = float(volumes[-1] / vol_sma) if vol_sma > 1e-12 else 1.0
        vol_confirm = _clip(0.65 + 0.35 * math.tanh((vol_ratio - 1.0) / 1.2), 0.45, 1.25)

        # ATR expansion ratio (short vs long ATR)
        a7 = latest_finite(atr_7_arr, atr_safe)
        a21 = latest_finite(atr_21_arr, atr_safe)
        atr_exp = float(a7 / max(a21, 1e-12))
        exp_confirm = _clip(0.75 + 0.30 * math.tanh((atr_exp - 1.0) / 0.5), 0.55, 1.20)

        score = _clip(brk_score * vol_confirm * exp_confirm, -1.0, 1.0)
        confidence = _clip(
            (0.54 if is_pierce else 0.24)
            + 0.24 * _clip((vol_ratio - 0.8) / 1.5, 0.0, 1.0)
            + 0.16 * _clip((atr_exp - 0.9) / 0.6, 0.0, 1.0),
            0.15,
            0.95,
        )

        status = "breakout pierce" if is_pierce else "channel proximity"
        rationale = (
            f"Donchian(20) {status} (pos {don_pos:+.2f}), vol {vol_ratio:.2f}x SMA, ATR exp {atr_exp:.2f}x."
        )
        return (
            "vol_breakout",
            score,
            confidence,
            rationale,
            {
                "donchian_pos": round(don_pos, 3),
                "vol_surge_ratio": round(vol_ratio, 3),
                "atr_expansion": round(atr_exp, 3),
                "breakout_active": is_pierce,
            },
        )

    # ------------------------------------------------------------------
    # Agent 6: Cross-Asset Lead-Lag / Multi-Horizon Autocorrelation
    # ------------------------------------------------------------------
    def _eval_cross_asset(
        self,
        symbol: str,
        closes: np.ndarray,
        btc_candles: list[Candle] | None,
        relative_strength: dict[str, Any] | None = None,
    ) -> tuple[str, float, float, str, dict[str, Any]]:
        n = closes.size
        is_crypto = symbol.endswith("-USD")
        is_alt_crypto = symbol in _NON_BTC_CRYPTO or (is_crypto and not symbol.startswith("BTC"))
        is_non_spy_equity = (not is_crypto) and symbol.upper() != "SPY"
        bench_label = "BTC" if is_crypto else "SPY"
        mode_name = "btc_lead_lag" if is_crypto else "spy_lead_lag"

        rs_score = float(relative_strength.get("rs_score", 0.0)) if isinstance(relative_strength, dict) else 0.0
        rs_pct = float(relative_strength.get("rs_percentile", 50.0)) if isinstance(relative_strength, dict) else None
        rs_tier = str(relative_strength.get("tier", "NEUTRAL")) if isinstance(relative_strength, dict) else None
        rs_excess_1d = float(relative_strength.get("excess_1d_pct", 0.0)) if isinstance(relative_strength, dict) else 0.0

        if (is_alt_crypto or is_non_spy_equity) and btc_candles is not None and len(btc_candles) >= 16 and n >= 16:
            bench_c = np.fromiter((float(c.close) for c in btc_candles[-60:]), dtype=np.float64)
            if bench_c.size >= 16 and bench_c[-6] > 0.0 and bench_c[-16] > 0.0 and closes[-6] > 0.0 and closes[-16] > 0.0:
                bench_ret_5 = float(bench_c[-1] / bench_c[-6] - 1.0)
                bench_ret_15 = float(bench_c[-1] / bench_c[-16] - 1.0)
                own_ret_5 = float(closes[-1] / closes[-6] - 1.0)
                own_ret_15 = float(closes[-1] / closes[-16] - 1.0)

                bench_tail = np.maximum(bench_c[-min(21, bench_c.size) :], 1e-12)
                bench_rets = np.diff(np.log(bench_tail))
                bench_vol = float(np.std(bench_rets, ddof=1)) if bench_rets.size >= 2 else 0.004
                vol_scale = max(bench_vol * math.sqrt(5.0), 0.004)

                # Catch-up lag + benchmark macro impulse alignment + Cross-Sectional Relative Strength
                lag_5 = bench_ret_5 - own_ret_5
                macro_impulse = 0.60 * bench_ret_5 + 0.40 * bench_ret_15

                catchup_term = math.tanh(lag_5 / (1.5 * vol_scale))
                macro_term = math.tanh(macro_impulse / (2.0 * vol_scale))
                lead_lag_score = _clip(0.55 * catchup_term + 0.45 * macro_term, -1.0, 1.0)
                if rs_pct is not None:
                    score = _clip(0.60 * lead_lag_score + 0.40 * rs_score, -1.0, 1.0)
                else:
                    score = lead_lag_score

                impulse_strength = min(1.0, abs(bench_ret_5) / (2.0 * vol_scale) + 0.30 * abs(lag_5) / vol_scale)
                rs_conf_boost = 0.10 if rs_tier in ("LEADER", "LAGGARD") else 0.0
                confidence = _clip(0.26 + 0.56 * impulse_strength + rs_conf_boost, 0.20, 0.92)

                rs_note = (
                    f" RS {rs_pct:.0f}th pct ({rs_tier} vs {bench_label}, {rs_excess_1d:+.2f}% 1d excess)."
                    if rs_pct is not None
                    else ""
                )
                rationale = (
                    f"{bench_label} 5b/15b impulse ({bench_ret_5 * 100:+.2f}%/{bench_ret_15 * 100:+.2f}%) vs "
                    f"{symbol} ({own_ret_5 * 100:+.2f}%), catch-up gap {lag_5 * 100:+.2f}%.{rs_note}"
                )
                return (
                    "cross_asset",
                    score,
                    confidence,
                    rationale,
                    {
                        "mode": mode_name,
                        "benchmark": bench_label,
                        "btc_ret_5_pct": round(bench_ret_5 * 100.0, 3),
                        "btc_ret_15_pct": round(bench_ret_15 * 100.0, 3),
                        "bench_ret_5_pct": round(bench_ret_5 * 100.0, 3),
                        "bench_ret_15_pct": round(bench_ret_15 * 100.0, 3),
                        "own_ret_5_pct": round(own_ret_5 * 100.0, 3),
                        "own_ret_15_pct": round(own_ret_15 * 100.0, 3),
                        "catchup_lag_pct": round(lag_5 * 100.0, 3),
                        "rs_percentile": rs_pct,
                        "rs_tier": rs_tier,
                        "rs_excess_1d_pct": round(rs_excess_1d, 3),
                    },
                )

        # BTC-USD, SPY, or fallback: multi-horizon relative strength + return autocorrelation
        if n < 10:
            return (
                "cross_asset",
                0.0,
                0.18,
                "Insufficient bars for multi-horizon momentum & autocorrelation.",
                {"mode": "multi_horizon_autocorr"},
            )

        rvol_tail = np.maximum(closes[-min(21, n) :], 1e-12)
        rvol_rets = np.diff(np.log(rvol_tail))
        vol_bar = max(float(np.std(rvol_rets, ddof=1)) if rvol_rets.size >= 2 else 0.003, 1e-4)
        l5 = min(5, n - 1)
        l15 = min(15, n - 1)
        l40 = min(40, n - 1)

        r5 = float(closes[-1] / max(closes[-1 - l5], 1e-12) - 1.0)
        r15 = float(closes[-1] / max(closes[-1 - l15], 1e-12) - 1.0)
        r40 = float(closes[-1] / max(closes[-1 - l40], 1e-12) - 1.0)

        m5 = r5 / (vol_bar * math.sqrt(l5))
        m15 = r15 / (vol_bar * math.sqrt(l15))
        m40 = r40 / (vol_bar * math.sqrt(l40))

        # Lag-1 autocorrelation of trailing log returns
        tail = np.maximum(closes[-min(n, 32) :], 1e-12)
        rets = np.diff(np.log(tail))
        autocorr = 0.0
        if rets.size >= 8:
            r0 = rets[:-1]
            r1 = rets[1:]
            std0 = float(np.std(r0))
            std1 = float(np.std(r1))
            if std0 > 1e-12 and std1 > 1e-12:
                autocorr = _clip(float(np.mean((r0 - np.mean(r0)) * (r1 - np.mean(r1))) / (std0 * std1)), -1.0, 1.0)

        raw_mom = 0.35 * math.tanh(m5 / 2.0) + 0.40 * math.tanh(m15 / 2.2) + 0.25 * math.tanh(m40 / 2.5)
        ac_factor = _clip(1.0 + 0.35 * autocorr, 0.55, 1.35)
        score = _clip(raw_mom * ac_factor, -1.0, 1.0)
        confidence = _clip(0.24 + 0.46 * abs(raw_mom) + 0.14 * max(0.0, autocorr), 0.18, 0.86)

        rationale = (
            f"Multi-horizon RS (5b {r5 * 100:+.2f}%, 15b {r15 * 100:+.2f}%, 40b {r40 * 100:+.2f}%), "
            f"lag-1 autocorr {autocorr:+.2f}."
        )
        return (
            "cross_asset",
            score,
            confidence,
            rationale,
            {
                "mode": "multi_horizon_autocorr",
                "ret_5_pct": round(r5 * 100.0, 3),
                "ret_15_pct": round(r15 * 100.0, 3),
                "ret_40_pct": round(r40 * 100.0, 3),
                "autocorr_lag1": round(autocorr, 3),
            },
        )

    # ------------------------------------------------------------------
    # Agent 8: Options Flow, Put/Call Skew & Unusual Sweeps (US Equities)
    # ------------------------------------------------------------------
    def _eval_options_flow(
        self,
        symbol: str,
        options_flow: dict[str, Any] | None,
    ) -> tuple[str, float, float, str, dict[str, Any]]:
        if not options_flow or not isinstance(options_flow, dict):
            return (
                "options_flow",
                0.0,
                0.0,
                "Options chain not applicable or awaiting cache refresh (0% weight; no signal dilution).",
                {"available": False},
            )

        call_vol = int(options_flow.get("call_volume", 0) or 0)
        put_vol = int(options_flow.get("put_volume", 0) or 0)
        total_vol = call_vol + put_vol
        if total_vol < 50:
            return (
                "options_flow",
                0.0,
                0.0,
                f"Low options liquidity for {symbol} ({total_vol} contracts; excluded from vote).",
                {"available": False, "total_volume": total_vol},
            )

        bias = _clip(float(options_flow.get("options_bias", 0.0) or 0.0), -1.0, 1.0)
        pcr = float(options_flow.get("put_call_vol_ratio", 1.0) or 1.0)
        c_sweeps = int(options_flow.get("unusual_call_sweeps", 0) or 0)
        p_sweeps = int(options_flow.get("unusual_put_sweeps", 0) or 0)
        iv_skew = float(options_flow.get("iv_skew_pct", 0.0) or 0.0)
        regime = str(options_flow.get("regime", "NEUTRAL"))

        vol_conf = _clip(math.log10(max(50, total_vol)) / 5.0, 0.25, 0.72)
        sweep_boost = _clip(abs(c_sweeps - p_sweeps) * 0.08, 0.0, 0.22)
        confidence = _clip(vol_conf + sweep_boost + 0.14 * abs(bias), 0.30, 0.94)

        rationale = (
            f"Options {regime.replace('_', ' ').lower()}: P/C vol {pcr:.2f} "
            f"(calls {call_vol:,} / puts {put_vol:,}), sweeps {c_sweeps}C/{p_sweeps}P, IV skew {iv_skew:+.1f}%."
        )
        return (
            "options_flow",
            bias,
            confidence,
            rationale,
            {
                "available": True,
                "put_call_vol_ratio": round(pcr, 3),
                "unusual_call_sweeps": c_sweeps,
                "unusual_put_sweeps": p_sweeps,
                "iv_skew_pct": round(iv_skew, 2),
                "regime": regime,
            },
        )

    def _neutral_signal(self, symbol: str, ts: float, price: float, cfg: BotConfig) -> CompositeSignal:
        agents = [
            AgentVote(
                agent_name=name,
                display_name=display,
                score=0.0,
                confidence=0.15,
                weight=round(1.0 / len(AGENT_DISPLAY_NAMES), 4),
                weighted_contribution=0.0,
                rationale="No market candles available.",
                key_metrics={},
            )
            for name, display in AGENT_DISPLAY_NAMES.items()
        ]
        sl = max(0.0, price * 0.9965)
        tp = price * 1.007
        return CompositeSignal(
            symbol=symbol,
            timestamp=ts,
            regime="MEAN_REVERTING",
            composite_score=0.0,
            confidence=0.15,
            action="HOLD",
            target_entry=price,
            stop_loss=sl,
            take_profit=tp,
            atr=price * 0.005,
            rsi_14=50.0,
            ema_9=price,
            ema_21=price,
            ema_55=price,
            vwap=price,
            adx_14=20.0,
            bb_upper=price * 1.01,
            bb_lower=price * 0.99,
            htf_bias=0.0,
            expected_edge_bps=0.0,
            ai_verdict="HOLD",
            ai_thesis="No market candles available.",
            agents=agents,
            rationale="MEAN_REVERTING regime (no candle data): neutral HOLD.",
        )
