"""Market Regime Classifier and Regime-Adaptive Strategy Weight Multipliers.

Classifies real-time market microstructure into one of four institutional regimes:
- ``TRENDING_UP``
- ``TRENDING_DOWN``
- ``MEAN_REVERTING``
- ``HIGH_VOLATILITY``

Uses strictly causal indicators: ADX(14), EMA(9/21/55) slope & ribbon alignment,
realized volatility ratio/percentile (10-bar vs 80-bar), and Hurst exponent proxy.
"""

from __future__ import annotations

import numpy as np

from backend.models import Candle, MarketRegime
from backend.strategies.indicators import (
    adx,
    atr,
    ema,
    extract_ohlcv,
    hurst_exponent,
    latest_finite,
    realized_volatility,
)

_REGIME_MULTIPLIERS: dict[MarketRegime, dict[str, float]] = {
    "TRENDING_UP": {
        "mtf_macro": 1.35,
        "trend": 1.45,
        "mean_reversion": 0.55,
        "microstructure": 1.00,
        "news_sentiment": 1.00,
        "vol_breakout": 1.25,
        "cross_asset": 1.15,
        "options_flow": 1.25,
    },
    "TRENDING_DOWN": {
        "mtf_macro": 1.35,
        "trend": 1.45,
        "mean_reversion": 0.55,
        "microstructure": 1.00,
        "news_sentiment": 1.00,
        "vol_breakout": 1.25,
        "cross_asset": 1.15,
        "options_flow": 1.25,
    },
    "MEAN_REVERTING": {
        "mtf_macro": 0.95,
        "trend": 0.65,
        "mean_reversion": 1.55,
        "microstructure": 1.20,
        "news_sentiment": 1.00,
        "vol_breakout": 0.60,
        "cross_asset": 1.00,
        "options_flow": 0.90,
    },
    "HIGH_VOLATILITY": {
        "mtf_macro": 1.25,
        "trend": 0.90,
        "mean_reversion": 0.75,
        "microstructure": 1.30,
        "news_sentiment": 1.45,
        "vol_breakout": 1.15,
        "cross_asset": 1.00,
        "options_flow": 1.40,
    },
}


def get_regime_multipliers(regime: MarketRegime) -> dict[str, float]:
    """Return regime-adaptive weight multipliers for all 8 alpha agents."""
    return dict(_REGIME_MULTIPLIERS.get(regime, _REGIME_MULTIPLIERS["MEAN_REVERTING"]))


def classify_regime_from_indicators(
    closes: np.ndarray,
    ema_9: np.ndarray,
    ema_21: np.ndarray,
    ema_55: np.ndarray,
    adx_14: np.ndarray,
    atr_14: np.ndarray,
) -> tuple[MarketRegime, dict[str, float]]:
    """Classify market regime from precomputed strictly-causal indicator arrays."""
    n = closes.size
    if n < 20:
        return "MEAN_REVERTING", {
            "adx_14": 20.0,
            "ema_alignment": 0.0,
            "ema_slope_norm": 0.0,
            "vol_short": 0.0,
            "vol_long": 0.0,
            "vol_ratio": 1.0,
            "vol_percentile": 0.5,
            "hurst": 0.5,
        }

    close_now = float(closes[-1])
    atr_now = latest_finite(atr_14, max(close_now * 0.005, 1e-6))
    atr_safe = max(atr_now, close_now * 1e-4, 1e-8)

    e9 = latest_finite(ema_9, close_now)
    e21 = latest_finite(ema_21, close_now)
    e55 = latest_finite(ema_55, e21)
    adx_val = latest_finite(adx_14, 20.0)

    # EMA ribbon alignment score in [-1.0, +1.0]
    if e9 > e21 > e55:
        ema_alignment = 1.0
    elif e9 < e21 < e55:
        ema_alignment = -1.0
    elif e9 > e21:
        ema_alignment = 0.5
    elif e9 < e21:
        ema_alignment = -0.5
    else:
        ema_alignment = 0.0

    # EMA(21) normalized slope over 5 bars
    slope_lookback = min(5, n - 1)
    if n > slope_lookback and np.isfinite(ema_21[-1]) and np.isfinite(ema_21[-1 - slope_lookback]):
        ema_slope_norm = float((ema_21[-1] - ema_21[-1 - slope_lookback]) / atr_safe)
    else:
        ema_slope_norm = float((closes[-1] - closes[-1 - slope_lookback]) / atr_safe)

    # Realized volatility: 10-bar short vs 80-bar baseline + trailing percentile
    safe_c = np.maximum(closes, 1e-12)
    log_rets = np.diff(np.log(safe_c))
    vol_10_arr = realized_volatility(closes, period=10)
    vol_short = latest_finite(vol_10_arr, 0.0)

    long_win = min(80, max(20, log_rets.size))
    if log_rets.size >= 2:
        vol_long = float(np.std(log_rets[-long_win:], ddof=1))
    else:
        vol_long = vol_short
    vol_ratio = float(vol_short / max(vol_long, 1e-8)) if vol_short > 0.0 else 1.0

    # Percentile of current 10-bar vol within the trailing 80 observations
    finite_v10 = vol_10_arr[np.isfinite(vol_10_arr)]
    if finite_v10.size >= 5:
        tail_v10 = finite_v10[-min(80, finite_v10.size) :]
        vol_percentile = float(np.mean(tail_v10 <= vol_short))
    else:
        vol_percentile = 0.5

    # Hurst exponent proxy on trailing window (up to 120 bars)
    hurst = hurst_exponent(closes[-min(n, 120) :])

    # Regime classification hierarchy
    is_vol_shock = (
        (vol_ratio >= 1.75 and vol_percentile >= 0.85 and vol_short >= 0.0035)
        or (vol_ratio >= 2.20 and vol_short >= 0.0020)
        or (vol_short >= 0.025 and vol_ratio >= 1.25)
    )

    is_trending = (
        (adx_val >= 23.0 and abs(ema_alignment) >= 0.5 and hurst >= 0.50)
        or (adx_val >= 28.0 and abs(ema_alignment) >= 0.5)
        or (abs(ema_alignment) >= 1.0 and hurst >= 0.58 and abs(ema_slope_norm) >= 0.35)
    )

    if is_vol_shock:
        regime: MarketRegime = "HIGH_VOLATILITY"
    elif is_trending:
        direction_score = ema_alignment + 0.5 * float(np.tanh(ema_slope_norm))
        regime = "TRENDING_UP" if direction_score >= 0.0 else "TRENDING_DOWN"
    else:
        regime = "MEAN_REVERTING"

    diagnostics = {
        "adx_14": round(float(adx_val), 3),
        "ema_alignment": round(float(ema_alignment), 3),
        "ema_slope_norm": round(float(ema_slope_norm), 4),
        "vol_short": round(float(vol_short), 6),
        "vol_long": round(float(vol_long), 6),
        "vol_ratio": round(float(vol_ratio), 4),
        "vol_percentile": round(float(vol_percentile), 4),
        "hurst": round(float(hurst), 4),
    }
    return regime, diagnostics


def detect_regime(candles: list[Candle]) -> tuple[MarketRegime, dict[str, float]]:
    """Classify current market regime and return ``(MarketRegime, diagnostics)``."""
    if not candles:
        return "MEAN_REVERTING", {
            "adx_14": 20.0,
            "ema_alignment": 0.0,
            "ema_slope_norm": 0.0,
            "vol_short": 0.0,
            "vol_long": 0.0,
            "vol_ratio": 1.0,
            "vol_percentile": 0.5,
            "hurst": 0.5,
        }

    _, highs, lows, closes, _ = extract_ohlcv(candles)
    ema_9 = ema(closes, 9)
    ema_21 = ema(closes, 21)
    ema_55 = ema(closes, 55)
    adx_14 = adx(highs, lows, closes, 14)
    atr_14 = atr(highs, lows, closes, 14)

    return classify_regime_from_indicators(
        closes=closes,
        ema_9=ema_9,
        ema_21=ema_21,
        ema_55=ema_55,
        adx_14=adx_14,
        atr_14=atr_14,
    )
