"""US-Equity Options Flow, Put/Call Volume Ratio & Implied Volatility Skew Analyzer.

Fetches nearest-expiry live options chains from Yahoo Finance (cached 15 minutes
per ticker, zero API key required, graceful non-blocking fallback if rate-limited)
to extract institutional positioning signals:
  - Call vs. Put Volume Ratio & Open Interest Ratio
  - Unusual Options Activity (strikes with volume > 2x open interest & >= 200 contracts)
  - Put-vs-Call ATM Implied Volatility Skew
  - Normalized `options_bias` in [-1.0, +1.0] (`BULLISH_CALL_FLOW` / `BEARISH_PUT_FLOW` / `NEUTRAL`)
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import httpx

logger = logging.getLogger("meridian.options_flow")

YAHOO_OPTIONS_URL = "https://query2.finance.yahoo.com/v7/finance/options/{symbol}"


def analyze_options_chain_payload(symbol: str, payload: dict[str, Any], now: float | None = None) -> dict[str, Any] | None:
    """Compute Call/Put flow, unusual sweep count, IV skew, and normalized options_bias from Yahoo options JSON."""
    ts = now if now is not None else time.time()
    try:
        res = ((payload.get("optionChain") or {}).get("result") or [None])[0]
        if not isinstance(res, dict):
            return None
        quote = res.get("quote") or {}
        spot = float(quote.get("regularMarketPrice") or 0.0)
        opt_list = res.get("options") or []
        if not opt_list:
            return None
        nearest = opt_list[0] or {}
        calls = nearest.get("calls") or []
        puts = nearest.get("puts") or []
        if not calls and not puts:
            return None

        call_vol = 0.0
        put_vol = 0.0
        call_oi = 0.0
        put_oi = 0.0
        unusual_calls = 0
        unusual_puts = 0
        near_call_ivs: list[float] = []
        near_put_ivs: list[float] = []

        for c in calls:
            vol = float(c.get("volume") or 0.0)
            oi = float(c.get("openInterest") or 0.0)
            strike = float(c.get("strike") or 0.0)
            iv = float(c.get("impliedVolatility") or 0.0)
            call_vol += vol
            call_oi += oi
            if vol >= 200.0 and (oi <= 0.0 or vol >= 2.0 * oi):
                unusual_calls += 1
            if spot > 0 and strike > 0 and abs(strike - spot) / spot <= 0.08 and 0.05 <= iv <= 3.0:
                near_call_ivs.append(iv)

        for p in puts:
            vol = float(p.get("volume") or 0.0)
            oi = float(p.get("openInterest") or 0.0)
            strike = float(p.get("strike") or 0.0)
            iv = float(p.get("impliedVolatility") or 0.0)
            put_vol += vol
            put_oi += oi
            if vol >= 200.0 and (oi <= 0.0 or vol >= 2.0 * oi):
                unusual_puts += 1
            if spot > 0 and strike > 0 and abs(strike - spot) / spot <= 0.08 and 0.05 <= iv <= 3.0:
                near_put_ivs.append(iv)

        total_vol = call_vol + put_vol
        total_oi = call_oi + put_oi
        put_call_vol_ratio = (put_vol / call_vol) if call_vol > 0 else (1.0 if put_vol == 0 else 3.0)
        put_call_oi_ratio = (put_oi / call_oi) if call_oi > 0 else 1.0

        avg_call_iv = (sum(near_call_ivs) / len(near_call_ivs)) if near_call_ivs else 0.0
        avg_put_iv = (sum(near_put_ivs) / len(near_put_ivs)) if near_put_ivs else 0.0
        iv_skew_pct = ((avg_put_iv - avg_call_iv) * 100.0) if (avg_call_iv > 0 and avg_put_iv > 0) else 0.0

        # Volume flow tilt in [-1, +1] (+1 = heavy call dominance, -1 = heavy put dominance)
        vol_imbalance = ((call_vol - put_vol) / total_vol) if total_vol >= 50.0 else 0.0
        sweep_imbalance = math.tanh((unusual_calls - unusual_puts) / 2.5)
        skew_term = -math.tanh((iv_skew_pct - 2.0) / 10.0) if (avg_call_iv > 0 and avg_put_iv > 0) else 0.0

        options_bias = max(-1.0, min(1.0, 0.55 * vol_imbalance + 0.30 * sweep_imbalance + 0.15 * skew_term))
        if options_bias >= 0.22:
            regime = "BULLISH_CALL_FLOW"
        elif options_bias <= -0.22:
            regime = "BEARISH_PUT_FLOW"
        else:
            regime = "NEUTRAL"

        return {
            "symbol": symbol.strip().upper(),
            "spot_price": round(spot, 2),
            "call_volume": int(call_vol),
            "put_volume": int(put_vol),
            "put_call_vol_ratio": round(put_call_vol_ratio, 3),
            "put_call_oi_ratio": round(put_call_oi_ratio, 3),
            "unusual_call_sweeps": unusual_calls,
            "unusual_put_sweeps": unusual_puts,
            "avg_atm_iv_pct": round(((avg_call_iv + avg_put_iv) * 50.0) if (avg_call_iv > 0 and avg_put_iv > 0) else 0.0, 1),
            "iv_skew_pct": round(iv_skew_pct, 2),
            "options_bias": round(options_bias, 4),
            "regime": regime,
            "total_oi": int(total_oi),
            "updated_at": ts,
        }
    except Exception as exc:
        logger.debug("Options chain analysis error for %s: %s", symbol, exc)
        return None


class OptionsFlowAnalyzer:
    """Cached async US-equity options chain flow & IV skew analyzer."""

    CACHE_TTL_S = 900.0  # 15 minutes per equity

    def __init__(self, timeout: float = 6.0) -> None:
        self._client = httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 MeridianQuant/4.0",
                "Accept": "application/json",
            },
        )
        self._cache: dict[str, dict[str, Any]] = {}

    async def close(self) -> None:
        await self._client.aclose()

    def get_cached(self, symbol: str) -> dict[str, Any] | None:
        return self._cache.get(symbol.strip().upper())

    def get_all_cached(self) -> dict[str, dict[str, Any]]:
        return dict(self._cache)

    async def refresh_symbol(self, symbol: str) -> dict[str, Any] | None:
        sym = symbol.strip().upper()
        if "-" in sym:
            return None
        now = time.time()
        cached = self._cache.get(sym)
        if cached is not None and (now - float(cached.get("updated_at", 0.0))) < self.CACHE_TTL_S:
            return cached

        try:
            resp = await self._client.get(YAHOO_OPTIONS_URL.format(symbol=sym))
            if resp.status_code != 200:
                return cached
            parsed = analyze_options_chain_payload(sym, resp.json(), now=now)
            if parsed is not None:
                self._cache[sym] = parsed
                return parsed
        except Exception as exc:
            logger.debug("Options chain fetch skipped for %s: %s", sym, exc)
        return cached
