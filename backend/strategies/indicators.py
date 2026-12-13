"""Vectorized, zero-lookahead technical indicators library for Meridian Quantitative Trading Desk.

All indicators operate strictly causally (output at index ``t`` depends only on
inputs ``0..t``) and accept either ``np.ndarray``, Python sequences of floats,
or ``list[Candle]`` where applicable.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from backend.models import Candle


def _to_float_array(values: np.ndarray | Sequence[float] | Sequence[Candle], attr: str = "close") -> np.ndarray:
    """Convert a 1D sequence, ndarray, or list of Candles into a float64 numpy array."""
    if isinstance(values, np.ndarray):
        return np.asarray(values, dtype=np.float64).ravel()
    n = len(values)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    first = values[0]
    if isinstance(first, Candle):
        return np.fromiter((float(getattr(c, attr)) for c in values), dtype=np.float64, count=n)
    return np.asarray(values, dtype=np.float64).ravel()


def extract_ohlcv(
    candles: Sequence[Candle],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (opens, highs, lows, closes, volumes) float64 arrays from candles."""
    n = len(candles)
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty, empty
    opens = np.empty(n, dtype=np.float64)
    highs = np.empty(n, dtype=np.float64)
    lows = np.empty(n, dtype=np.float64)
    closes = np.empty(n, dtype=np.float64)
    volumes = np.empty(n, dtype=np.float64)
    for i, c in enumerate(candles):
        opens[i] = c.open
        highs[i] = c.high
        lows[i] = c.low
        closes[i] = c.close
        volumes[i] = c.volume
    return opens, highs, lows, closes, volumes


def sma(values: np.ndarray | Sequence[float] | Sequence[Candle], period: int) -> np.ndarray:
    """Simple Moving Average (strictly causal). Warmup indices ``< period - 1`` are NaN."""
    arr = _to_float_array(values)
    n = arr.size
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n < period:
        return out
    if period == 1:
        return arr.copy()

    windows = sliding_window_view(arr, period)
    out[period - 1 :] = np.mean(windows, axis=1)
    return out


def ema(values: np.ndarray | Sequence[float] | Sequence[Candle], period: int) -> np.ndarray:
    """Exponential Moving Average seeded with the initial ``period``-bar SMA.

    Handles leading NaNs cleanly (e.g., when computing MACD signal line on MACD).
    """
    arr = _to_float_array(values)
    n = arr.size
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n < period:
        return out

    # Fast path when no NaNs exist (common case for closes)
    if np.isfinite(arr).all():
        vals = arr.tolist()
        prev = sum(vals[:period]) / period
        alpha = 2.0 / (period + 1.0)
        one_minus_alpha = 1.0 - alpha
        res = [math.nan] * (period - 1)
        res.append(prev)
        append = res.append
        for val in vals[period:]:
            prev = alpha * val + one_minus_alpha * prev
            append(prev)
        return np.asarray(res, dtype=np.float64)

    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return out
    start = int(np.argmax(finite_mask))
    if n - start < period:
        return out

    # Find first contiguous window of length `period` with all finite values
    seed_end = -1
    for idx in range(start, n - period + 1):
        if np.all(finite_mask[idx : idx + period]):
            seed_end = idx + period - 1
            out[seed_end] = float(np.mean(arr[idx : idx + period]))
            break

    if seed_end < 0:
        return out

    alpha = 2.0 / (period + 1.0)
    one_minus_alpha = 1.0 - alpha
    prev = float(out[seed_end])
    vals = arr.tolist()
    isfinite = math.isfinite
    tail = [0.0] * (n - seed_end - 1)
    for k, val in enumerate(vals[seed_end + 1 :]):
        if isfinite(val):
            prev = alpha * val + one_minus_alpha * prev
        tail[k] = prev
    out[seed_end + 1 :] = tail
    return out


def rsi(closes: np.ndarray | Sequence[float] | Sequence[Candle], period: int = 14) -> np.ndarray:
    """Relative Strength Index with Wilder smoothing, strictly bounded in ``[0, 100]``."""
    arr = _to_float_array(closes)
    n = arr.size
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n <= period:
        return out

    deltas = np.diff(arr).tolist()
    gains = [d if d > 0.0 else 0.0 for d in deltas]
    losses = [-d if d < 0.0 else 0.0 for d in deltas]

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    res = [math.nan] * period
    if avg_loss <= 1e-15 and avg_gain <= 1e-15:
        res.append(50.0)
    elif avg_loss <= 1e-15:
        res.append(100.0)
    elif avg_gain <= 1e-15:
        res.append(0.0)
    else:
        res.append(100.0 - (100.0 / (1.0 + avg_gain / avg_loss)))

    inv_p = 1.0 / period
    pm1 = period - 1.0
    append = res.append
    for g, lo in zip(gains[period:], losses[period:]):
        avg_gain = (avg_gain * pm1 + g) * inv_p
        avg_loss = (avg_loss * pm1 + lo) * inv_p
        if avg_loss <= 1e-15 and avg_gain <= 1e-15:
            append(50.0)
        elif avg_loss <= 1e-15:
            append(100.0)
        elif avg_gain <= 1e-15:
            append(0.0)
        else:
            r = 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
            append(0.0 if r < 0.0 else (100.0 if r > 100.0 else r))

    return np.asarray(res, dtype=np.float64)


def macd(
    closes: np.ndarray | Sequence[float] | Sequence[Candle],
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Moving Average Convergence Divergence returning ``(macd_line, signal_line, histogram)``."""
    arr = _to_float_array(closes)
    ema_fast = ema(arr, fast)
    ema_slow = ema(arr, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def atr(
    highs: np.ndarray | Sequence[float] | Sequence[Candle],
    lows: np.ndarray | Sequence[float] | None = None,
    closes: np.ndarray | Sequence[float] | None = None,
    period: int = 14,
) -> np.ndarray:
    """Average True Range using Wilder smoothing.

    Supports either ``atr(highs, lows, closes, period)`` or ``atr(candles, period=14)``.
    """
    if lows is None and closes is None and len(highs) > 0 and isinstance(highs[0], Candle):
        _, h, l, c, _ = extract_ohlcv(highs)  # type: ignore[arg-type]
    else:
        h = _to_float_array(highs, "high")
        l = _to_float_array(lows if lows is not None else highs, "low")
        c = _to_float_array(closes if closes is not None else highs, "close")

    n = c.size
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n < period:
        return out

    tr = np.empty(n, dtype=np.float64)
    tr[0] = max(0.0, float(h[0] - l[0]))
    if n > 1:
        hl = h[1:] - l[1:]
        hc = np.abs(h[1:] - c[:-1])
        lc = np.abs(l[1:] - c[:-1])
        tr[1:] = np.maximum(np.maximum(hl, hc), lc)

    tr_list = tr.tolist()
    prev = sum(tr_list[:period]) / period
    res = [math.nan] * (period - 1)
    res.append(prev)
    inv_p = 1.0 / period
    pm1 = period - 1.0
    append = res.append
    for val in tr_list[period:]:
        prev = (prev * pm1 + val) * inv_p
        append(prev)
    return np.asarray(res, dtype=np.float64)


def bollinger_bands(
    closes: np.ndarray | Sequence[float] | Sequence[Candle],
    period: int = 20,
    num_std: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bollinger Bands returning ``(upper, middle, lower)``."""
    arr = _to_float_array(closes)
    n = arr.size
    upper = np.full(n, np.nan, dtype=np.float64)
    mid = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n < period:
        return upper, mid, lower

    windows = sliding_window_view(arr, period)
    means = np.mean(windows, axis=1)
    stds = np.std(windows, axis=1, ddof=0)
    mid[period - 1 :] = means
    upper[period - 1 :] = means + num_std * stds
    lower[period - 1 :] = means - num_std * stds
    return upper, mid, lower


def keltner_channels(
    highs: np.ndarray | Sequence[float] | Sequence[Candle],
    lows: np.ndarray | Sequence[float] | None = None,
    closes: np.ndarray | Sequence[float] | None = None,
    period: int = 20,
    atr_mult: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keltner Channels returning ``(upper, middle, lower)``."""
    if lows is None and closes is None and len(highs) > 0 and isinstance(highs[0], Candle):
        _, h, l, c, _ = extract_ohlcv(highs)  # type: ignore[arg-type]
    else:
        h = _to_float_array(highs, "high")
        l = _to_float_array(lows if lows is not None else highs, "low")
        c = _to_float_array(closes if closes is not None else highs, "close")

    mid = ema(c, period)
    atr_vals = atr(h, l, c, period)
    upper = mid + atr_mult * atr_vals
    lower = mid - atr_mult * atr_vals
    return upper, mid, lower


def vwap(
    highs: np.ndarray | Sequence[float] | Sequence[Candle],
    lows: np.ndarray | Sequence[float] | None = None,
    closes: np.ndarray | Sequence[float] | None = None,
    volumes: np.ndarray | Sequence[float] | None = None,
    window: int = 60,
) -> np.ndarray:
    """Rolling Volume-Weighted Average Price (expanding over initial ``< window`` bars)."""
    if lows is None and closes is None and volumes is None and len(highs) > 0 and isinstance(highs[0], Candle):
        _, h, l, c, v = extract_ohlcv(highs)  # type: ignore[arg-type]
    else:
        h = _to_float_array(highs, "high")
        l = _to_float_array(lows if lows is not None else highs, "low")
        c = _to_float_array(closes if closes is not None else highs, "close")
        v = _to_float_array(volumes if volumes is not None else np.ones_like(c), "volume")

    n = c.size
    if n == 0:
        return np.empty(0, dtype=np.float64)

    tp = (h + l + c) / 3.0
    v_safe = np.maximum(v, 0.0)
    pv = tp * v_safe

    cum_pv = np.cumsum(pv)
    cum_v = np.cumsum(v_safe)

    win_pv = cum_pv.copy()
    win_v = cum_v.copy()
    if window > 0 and n > window:
        win_pv[window:] = cum_pv[window:] - cum_pv[:-window]
        win_v[window:] = cum_v[window:] - cum_v[:-window]

    out = np.where(win_v > 1e-12, win_pv / np.where(win_v > 1e-12, win_v, 1.0), tp)
    return out


def adx_components(
    highs: np.ndarray | Sequence[float] | Sequence[Candle],
    lows: np.ndarray | Sequence[float] | None = None,
    closes: np.ndarray | Sequence[float] | None = None,
    period: int = 14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Wilder's ``(adx, plus_di, minus_di)`` arrays, all bounded in ``[0, 100]``."""
    if lows is None and closes is None and len(highs) > 0 and isinstance(highs[0], Candle):
        _, h, l, c, _ = extract_ohlcv(highs)  # type: ignore[arg-type]
    else:
        h = _to_float_array(highs, "high")
        l = _to_float_array(lows if lows is not None else highs, "low")
        c = _to_float_array(closes if closes is not None else highs, "close")

    n = c.size
    adx_out = np.full(n, np.nan, dtype=np.float64)
    pdi_out = np.full(n, np.nan, dtype=np.float64)
    mdi_out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n <= period:
        return adx_out, pdi_out, mdi_out

    up_move = h[1:] - h[:-1]
    down_move = l[:-1] - l[1:]
    plus_dm = np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0)

    hl = h[1:] - l[1:]
    hc = np.abs(h[1:] - c[:-1])
    lc = np.abs(l[1:] - c[:-1])
    tr = np.maximum(np.maximum(hl, hc), lc)

    tr_l = tr.tolist()
    pdm_l = plus_dm.tolist()
    mdm_l = minus_dm.tolist()

    sm_tr = sum(tr_l[:period])
    sm_pdm = sum(pdm_l[:period])
    sm_mdm = sum(mdm_l[:period])

    dx_list = [math.nan] * period
    pdi_list = [math.nan] * period
    mdi_list = [math.nan] * period
    inv_p = 1.0 / period
    keep = 1.0 - inv_p

    for i in range(period, n):
        if i > period:
            idx = i - 1
            sm_tr = sm_tr * keep + tr_l[idx]
            sm_pdm = sm_pdm * keep + pdm_l[idx]
            sm_mdm = sm_mdm * keep + mdm_l[idx]

        if sm_tr > 1e-15:
            inv_tr = 100.0 / sm_tr
            pdi = sm_pdm * inv_tr
            mdi = sm_mdm * inv_tr
        else:
            pdi = 0.0
            mdi = 0.0

        pdi_list.append(0.0 if pdi < 0.0 else (100.0 if pdi > 100.0 else pdi))
        mdi_list.append(0.0 if mdi < 0.0 else (100.0 if mdi > 100.0 else mdi))
        denom = pdi + mdi
        dx_list.append((100.0 * abs(pdi - mdi) / denom) if denom > 1e-15 else 0.0)

    first_adx_idx = 2 * period - 1
    if n > first_adx_idx:
        adx_list = [math.nan] * first_adx_idx
        prev_adx = sum(dx_list[period : first_adx_idx + 1]) * inv_p
        adx_list.append(0.0 if prev_adx < 0.0 else (100.0 if prev_adx > 100.0 else prev_adx))
        pm1 = period - 1.0
        for d in dx_list[first_adx_idx + 1 :]:
            prev_adx = (prev_adx * pm1 + d) * inv_p
            adx_list.append(0.0 if prev_adx < 0.0 else (100.0 if prev_adx > 100.0 else prev_adx))
        adx_out = np.asarray(adx_list, dtype=np.float64)

    return (
        adx_out,
        np.asarray(pdi_list, dtype=np.float64),
        np.asarray(mdi_list, dtype=np.float64),
    )


def adx(
    highs: np.ndarray | Sequence[float] | Sequence[Candle],
    lows: np.ndarray | Sequence[float] | None = None,
    closes: np.ndarray | Sequence[float] | None = None,
    period: int = 14,
) -> np.ndarray:
    """Average Directional Index (Wilder smoothing), bounded in ``[0, 100]``."""
    adx_vals, _, _ = adx_components(highs, lows, closes, period=period)
    return adx_vals


def donchian(
    highs: np.ndarray | Sequence[float] | Sequence[Candle],
    lows: np.ndarray | Sequence[float] | None = None,
    period: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Donchian Channels returning ``(upper, middle, lower)``."""
    if lows is None and len(highs) > 0 and isinstance(highs[0], Candle):
        _, h, l, _, _ = extract_ohlcv(highs)  # type: ignore[arg-type]
    else:
        h = _to_float_array(highs, "high")
        l = _to_float_array(lows if lows is not None else highs, "low")

    n = h.size
    upper = np.full(n, np.nan, dtype=np.float64)
    mid = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n < period:
        return upper, mid, lower

    hi = np.max(sliding_window_view(h, period), axis=1)
    lo = np.min(sliding_window_view(l, period), axis=1)
    upper[period - 1 :] = hi
    lower[period - 1 :] = lo
    mid[period - 1 :] = 0.5 * (hi + lo)
    return upper, mid, lower


def zscore(values: np.ndarray | Sequence[float] | Sequence[Candle], period: int = 20) -> np.ndarray:
    """Rolling Z-score ``(x - SMA_period) / STD_period``."""
    arr = _to_float_array(values)
    n = arr.size
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 1 or n < period:
        return out

    windows = sliding_window_view(arr, period)
    means = np.mean(windows, axis=1)
    stds = np.std(windows, axis=1, ddof=0)
    diffs = arr[period - 1 :] - means
    out[period - 1 :] = np.where(stds > 1e-12, diffs / np.where(stds > 1e-12, stds, 1.0), 0.0)
    return out


def hurst_exponent(closes: np.ndarray | Sequence[float] | Sequence[Candle]) -> float:
    """Estimate Hurst exponent via multi-lag log-price displacement scaling, clipped to ``[0.1, 0.9]``.

    - ``H > 0.55``: persistent / trending regime
    - ``H ~ 0.50``: random walk
    - ``H < 0.45``: anti-persistent / mean-reverting regime
    """
    arr = _to_float_array(closes)
    n = arr.size
    if n < 20:
        return 0.5

    safe = arr[arr > 0.0]
    if safe.size < 20:
        return 0.5

    log_p = np.log(safe)
    if float(np.std(log_p)) < 1e-12:
        return 0.5

    max_lag = min(20, max(4, safe.size // 4))
    candidate_lags = [2, 3, 4, 6, 8, 12, 16, 20]
    lags = [lag for lag in candidate_lags if lag <= max_lag]
    if len(lags) < 3:
        lags = list(range(1, max_lag + 1))

    log_lags: list[float] = []
    log_rms: list[float] = []
    for lag in lags:
        diffs = log_p[lag:] - log_p[:-lag]
        msd = float(np.mean(diffs * diffs))
        if msd > 1e-18:
            log_lags.append(float(np.log(lag)))
            log_rms.append(0.5 * float(np.log(msd)))

    if len(log_lags) < 2:
        return 0.5

    x = np.asarray(log_lags, dtype=np.float64)
    y = np.asarray(log_rms, dtype=np.float64)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    denom = float(np.sum((x - x_mean) ** 2))
    if denom <= 1e-15:
        return 0.5
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
    return float(np.clip(slope, 0.1, 0.9))


def realized_volatility(
    closes: np.ndarray | Sequence[float] | Sequence[Candle],
    period: int = 20,
) -> np.ndarray:
    """Rolling per-bar realized volatility (sample std of log returns)."""
    arr = _to_float_array(closes)
    n = arr.size
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 1 or n <= period:
        return out

    safe = np.maximum(arr, 1e-12)
    log_rets = np.diff(np.log(safe))
    windows = sliding_window_view(log_rets, period)
    out[period:] = np.std(windows, axis=1, ddof=1)
    return out


def _clean_series_for_json(arr: np.ndarray, decimals: int = 6) -> list[float | None]:
    """Convert numpy array to JSON-safe Python list replacing NaN/Inf with None."""
    result: list[float | None] = []
    for val in arr:
        f = float(val)
        if np.isfinite(f):
            result.append(round(f, decimals))
        else:
            result.append(None)
    return result


def compute_chart_overlays(candles: list[Candle]) -> dict[str, list[float | None]]:
    """Compute chart indicator overlays aligned 1:1 with ``candles`` with JSON-safe ``None`` warmups."""
    if not candles:
        return {
            "ema_9": [],
            "ema_21": [],
            "ema_55": [],
            "vwap": [],
            "bb_upper": [],
            "bb_lower": [],
        }

    _, highs, lows, closes, volumes = extract_ohlcv(candles)
    ema_9 = ema(closes, 9)
    ema_21 = ema(closes, 21)
    ema_55 = ema(closes, 55)
    vwap_arr = vwap(highs, lows, closes, volumes, window=60)
    bb_upper, _, bb_lower = bollinger_bands(closes, period=20, num_std=2.0)

    return {
        "ema_9": _clean_series_for_json(ema_9),
        "ema_21": _clean_series_for_json(ema_21),
        "ema_55": _clean_series_for_json(ema_55),
        "vwap": _clean_series_for_json(vwap_arr),
        "bb_upper": _clean_series_for_json(bb_upper),
        "bb_lower": _clean_series_for_json(bb_lower),
    }


def latest_finite(arr: np.ndarray, default: float) -> float:
    """Return the last finite float in ``arr`` or ``default``."""
    if arr.size == 0:
        return default
    val = float(arr[-1])
    if np.isfinite(val):
        return val
    finite = arr[np.isfinite(arr)]
    return float(finite[-1]) if finite.size > 0 else default
