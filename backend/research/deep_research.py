"""Institutional Equity Deep Research Engine for Meridian All-Seeing Eye.

Combines 5 real-time institutional data & intelligence layers for ANY ticker
(in-universe equities/ETFs/crypto or any user-supplied US stock/ETF ticker):

1. Yahoo Finance Multi-Horizon Market Data (1d/1y, 1h/1mo, 15m/5d + SPY 1y benchmark):
   Multi-horizon returns, Relative Strength (Alpha) vs SPY, OLS Beta, annualized
   volatility, 1Y Sharpe ratio, 1Y max drawdown, 52-week positioning, dollar volume,
   technical support/resistance pivots (20d/60d swings + 50d/200d SMA), and a
   Multi-Timeframe (15m / 1h / 1d) alignment matrix.
2. Official U.S. SEC EDGAR Audited Fundamentals & Filings:
   Company submissions metadata, latest 8 clickable SEC filings (10-K, 10-Q, 8-K,
   20-F, 6-K, Form 4), and XBRL companyfacts across both US-GAAP and IFRS-Full
   taxonomies (Revenue + YoY growth, Net Income & Margin, Operating Income & Margin,
   Cash, Total Debt, Diluted EPS, Shares Outstanding, implied Market Cap & P/E).
3. Ticker-Specific Live Financial News & Domain-Calibrated Financial NLP.
4. Temporal Knowledge Graph Memory (Graph-RAG) & Live 7-Agent Consensus overlay.
5. 4-Pillar Composite Research Rating (0-100), Bull/Bear Thesis, €5,000 ATR-Risk
   Trade Plan, Optional LLM Qualitative Synthesis, and Institutional Markdown Dossier.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import math
import re
import time
from datetime import date, datetime, timezone
from typing import Any

import httpx
import numpy as np

from backend.ai.llm_strategist import LLMStrategist, _extract_json_object
from backend.ai.memory_graph import TemporalMemoryGraph
from backend.config import SEC_USER_AGENT, SYMBOL_MAP
from backend.models import CompositeSignal, NewsItem
from backend.news.sentiment_engine import NewsSentimentEngine
from backend.strategies.indicators import atr as calc_atr
from backend.strategies.indicators import ema as calc_ema
from backend.strategies.indicators import rsi as calc_rsi
from backend.strategies.indicators import sma as calc_sma

logger = logging.getLogger("meridian.research")

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart"
YAHOO_RSS_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_nodash}/{doc}"

YAHOO_USER_AGENT = "Mozilla/5.0 MeridianQuant/1.0"
TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,11}$")

KNOWN_ETFS: frozenset[str] = frozenset(
    {
        "SPY",
        "QQQ",
        "IWM",
        "DIA",
        "VOO",
        "VTI",
        "IVV",
        "VEA",
        "VWO",
        "EEM",
        "GLD",
        "SLV",
        "TLT",
        "IEF",
        "HYG",
        "LQD",
        "XLK",
        "XLF",
        "XLE",
        "XLV",
        "XLI",
        "SMH",
        "SOXX",
        "ARKK",
        "IBIT",
        "FBTC",
    }
)

PREFERRED_CURRENCIES: tuple[str, ...] = ("USD", "EUR", "GBP", "CAD", "CHF", "JPY", "CNY")
PREFERRED_EPS_UNITS: tuple[str, ...] = (
    "USD/shares",
    "EUR/shares",
    "GBP/shares",
    "CAD/shares",
    "CHF/shares",
    "JPY/shares",
)

MAJOR_FILING_FORMS: frozenset[str] = frozenset(
    {"10-K", "10-K/A", "10-Q", "10-Q/A", "20-F", "20-F/A", "40-F", "6-K", "8-K"}
)
TRACKED_FILING_FORMS: frozenset[str] = MAJOR_FILING_FORMS | frozenset({"4"})

ANNUAL_FORMS: frozenset[str] = frozenset({"10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"})
PERIODIC_FORMS: frozenset[str] = ANNUAL_FORMS | frozenset({"10-Q", "10-Q/A", "6-K"})

RISK_FREE_ANNUAL: float = 0.0425


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _parse_iso_date(raw: str | None) -> date | None:
    if not raw or len(raw) < 10:
        return None
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        return None


def _fmt_money_compact(val: float | None, currency: str = "USD") -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    sym = {"USD": "$", "EUR": "€", "GBP": "£"}.get((currency or "USD").upper(), f"{currency} ")
    sign = "-" if val < 0 else ""
    av = abs(val)
    if av >= 1e12:
        return f"{sign}{sym}{av / 1e12:.2f}T"
    if av >= 1e9:
        return f"{sign}{sym}{av / 1e9:.2f}B"
    if av >= 1e6:
        return f"{sign}{sym}{av / 1e6:.2f}M"
    if av >= 1e3:
        return f"{sign}{sym}{av / 1e3:.2f}K"
    return f"{sign}{sym}{av:,.2f}"


def _fmt_pct(val: float | None, signed: bool = True) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val:+.2f}%" if signed else f"{val:.2f}%"


def _fmt_num(val: float | None, decimals: int = 2, suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val:,.{decimals}f}{suffix}"


def _normalize_symbol(symbol: str) -> str:
    cleaned = (symbol or "").strip().upper()
    if not cleaned or not TICKER_RE.match(cleaned):
        raise ValueError(f"Invalid ticker symbol: {symbol!r}")
    return cleaned


def _infer_market_state(meta: dict[str, Any], is_crypto: bool) -> str:
    if is_crypto:
        return "REGULAR"
    raw_state = str(meta.get("marketState") or "").upper()
    if raw_state in ("REGULAR", "PRE", "POST", "CLOSED"):
        return raw_state
    if raw_state in ("PREPRE",):
        return "PRE"
    if raw_state in ("POSTPOST",):
        return "POST"

    periods = meta.get("currentTradingPeriod") or {}
    now = time.time()
    for state_key, label in (("regular", "REGULAR"), ("pre", "PRE"), ("post", "POST")):
        p = periods.get(state_key) or {}
        start = p.get("start")
        end = p.get("end")
        if start is not None and end is not None:
            try:
                if float(start) <= now <= float(end):
                    return label
            except (TypeError, ValueError):
                pass
    return "CLOSED"


class EquityDeepResearchEngine:
    """Institutional equity research engine combining SEC EDGAR, Yahoo quant, NLP & AI."""

    SEC_TICKERS_TTL_S: float = 6 * 3600.0
    SPY_BARS_TTL_S: float = 300.0
    DOSSIER_TTL_S: float = 120.0

    def __init__(self, timeout: float = 15.0) -> None:
        self._timeout = timeout
        self._sec_client: httpx.AsyncClient | None = None
        self._yf_client: httpx.AsyncClient | None = None
        self._sec_sem = asyncio.Semaphore(4)
        self._sec_tickers_lock = asyncio.Lock()

        # Caches
        self._sec_ticker_map: dict[str, dict[str, Any]] = {}
        self._sec_ticker_map_ts: float = 0.0
        self._spy_1y_cache: tuple[float, dict[str, Any]] | None = None
        self._dossier_cache: dict[str, tuple[float, dict[str, Any]]] = {}

        # Internal fallback NLP scorer when caller doesn't pass NewsSentimentEngine
        self._fallback_news_engine = NewsSentimentEngine(timeout=10.0)

    def _get_sec_client(self) -> httpx.AsyncClient:
        if self._sec_client is None or self._sec_client.is_closed:
            self._sec_client = httpx.AsyncClient(
                headers={
                    "User-Agent": SEC_USER_AGENT,
                    "Accept": "application/json",
                    "Accept-Encoding": "gzip, deflate",
                },
                timeout=httpx.Timeout(self._timeout),
                follow_redirects=True,
                limits=httpx.Limits(max_connections=12, max_keepalive_connections=6),
            )
        return self._sec_client

    def _get_yf_client(self) -> httpx.AsyncClient:
        if self._yf_client is None or self._yf_client.is_closed:
            self._yf_client = httpx.AsyncClient(
                headers={
                    "User-Agent": YAHOO_USER_AGENT,
                    "Accept": "application/json, application/rss+xml, application/xml, text/xml, */*",
                },
                timeout=httpx.Timeout(self._timeout),
                follow_redirects=True,
                limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
            )
        return self._yf_client

    async def close(self) -> None:
        """Close underlying async HTTP clients cleanly."""
        if self._sec_client is not None and not self._sec_client.is_closed:
            await self._sec_client.aclose()
        self._sec_client = None
        if self._yf_client is not None and not self._yf_client.is_closed:
            await self._yf_client.aclose()
        self._yf_client = None
        await self._fallback_news_engine.close()

    # ------------------------------------------------------------------
    # HTTP Helpers (Yahoo Finance & SEC EDGAR)
    # ------------------------------------------------------------------

    async def _sec_get_json(self, url: str) -> dict[str, Any] | None:
        client = self._get_sec_client()
        async with self._sec_sem:
            for attempt in range(2):
                try:
                    resp = await client.get(url)
                    if resp.status_code == 404:
                        return None
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                        await asyncio.sleep(0.35)
                        continue
                    if resp.status_code >= 400:
                        logger.warning("SEC EDGAR HTTP %d for %s", resp.status_code, url)
                        return None
                    return resp.json()
                except (httpx.HTTPError, ValueError) as exc:
                    if attempt == 0:
                        await asyncio.sleep(0.25)
                        continue
                    logger.warning("SEC EDGAR error for %s: %s", url, exc)
                    return None
        return None

    async def _load_sec_ticker_map(self) -> dict[str, dict[str, Any]]:
        now = time.time()
        if self._sec_ticker_map and (now - self._sec_ticker_map_ts) < self.SEC_TICKERS_TTL_S:
            return self._sec_ticker_map

        async with self._sec_tickers_lock:
            now = time.time()
            if self._sec_ticker_map and (now - self._sec_ticker_map_ts) < self.SEC_TICKERS_TTL_S:
                return self._sec_ticker_map
            payload = await self._sec_get_json(SEC_TICKERS_URL)
            if isinstance(payload, dict) and payload:
                mapping: dict[str, dict[str, Any]] = {}
                for entry in payload.values():
                    if not isinstance(entry, dict):
                        continue
                    ticker = str(entry.get("ticker") or "").strip().upper()
                    cik_raw = entry.get("cik_str")
                    if ticker and cik_raw is not None:
                        cik10 = str(int(cik_raw)).zfill(10)
                        mapping[ticker] = {
                            "cik": cik10,
                            "title": str(entry.get("title") or "").strip(),
                        }
                if mapping:
                    self._sec_ticker_map = mapping
                    self._sec_ticker_map_ts = time.time()
        return self._sec_ticker_map

    def _lookup_sec_entry(
        self,
        symbol: str,
        ticker_map: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        if symbol in ticker_map:
            return ticker_map[symbol]
        alt_dash = symbol.replace(".", "-")
        if alt_dash in ticker_map:
            return ticker_map[alt_dash]
        alt_dot = symbol.replace("-", ".")
        if alt_dot in ticker_map:
            return ticker_map[alt_dot]
        return None

    async def _fetch_yahoo_chart(
        self,
        symbol: str,
        interval: str,
        range_str: str,
    ) -> dict[str, Any] | None:
        client = self._get_yf_client()
        url = f"{YAHOO_CHART_URL}/{symbol}"
        params = {
            "interval": interval,
            "range": range_str,
            "includePrePost": "false",
        }
        for attempt in range(2):
            try:
                resp = await client.get(url, params=params)
                if resp.status_code == 429 and attempt == 0:
                    await asyncio.sleep(0.35)
                    continue
                if resp.status_code >= 400:
                    logger.warning(
                        "Yahoo chart HTTP %d for %s (%s/%s)",
                        resp.status_code,
                        symbol,
                        interval,
                        range_str,
                    )
                    return None
                payload = resp.json()
                results = (payload.get("chart") or {}).get("result") or []
                if not results:
                    return None
                return self._parse_yahoo_result(results[0])
            except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
                if attempt == 0:
                    await asyncio.sleep(0.25)
                    continue
                logger.warning("Yahoo chart error for %s (%s/%s): %s", symbol, interval, range_str, exc)
                return None
        return None

    @staticmethod
    def _parse_yahoo_result(res: dict[str, Any]) -> dict[str, Any]:
        meta = res.get("meta") or {}
        timestamps = res.get("timestamp") or []
        quote_list = (res.get("indicators") or {}).get("quote") or []
        q = quote_list[0] if quote_list else {}

        opens_raw = q.get("open") or []
        highs_raw = q.get("high") or []
        lows_raw = q.get("low") or []
        closes_raw = q.get("close") or []
        vols_raw = q.get("volume") or []

        n = min(len(timestamps), len(closes_raw))
        ts_clean: list[int] = []
        o_clean: list[float] = []
        h_clean: list[float] = []
        l_clean: list[float] = []
        c_clean: list[float] = []
        v_clean: list[float] = []

        for i in range(n):
            c_val = closes_raw[i]
            if c_val is None or not math.isfinite(float(c_val)) or float(c_val) <= 0:
                continue
            cf = float(c_val)
            of = float(opens_raw[i]) if i < len(opens_raw) and opens_raw[i] is not None else cf
            hf = float(highs_raw[i]) if i < len(highs_raw) and highs_raw[i] is not None else max(of, cf)
            lf = float(lows_raw[i]) if i < len(lows_raw) and lows_raw[i] is not None else min(of, cf)
            vf = float(vols_raw[i]) if i < len(vols_raw) and vols_raw[i] is not None else 0.0
            hf = max(hf, of, cf)
            lf = min(lf, of, cf)
            if lf <= 0:
                continue
            ts_clean.append(int(timestamps[i]))
            o_clean.append(of)
            h_clean.append(hf)
            l_clean.append(lf)
            c_clean.append(cf)
            v_clean.append(max(0.0, vf))

        return {
            "meta": meta,
            "timestamps": ts_clean,
            "opens": np.asarray(o_clean, dtype=np.float64),
            "highs": np.asarray(h_clean, dtype=np.float64),
            "lows": np.asarray(l_clean, dtype=np.float64),
            "closes": np.asarray(c_clean, dtype=np.float64),
            "volumes": np.asarray(v_clean, dtype=np.float64),
        }

    async def _get_spy_1y(self, force_refresh: bool = False) -> dict[str, Any] | None:
        now = time.time()
        if (
            not force_refresh
            and self._spy_1y_cache is not None
            and (now - self._spy_1y_cache[0]) < self.SPY_BARS_TTL_S
        ):
            return self._spy_1y_cache[1]
        data = await self._fetch_yahoo_chart("SPY", "1d", "1y")
        if data is not None and len(data["closes"]) > 20:
            self._spy_1y_cache = (time.time(), data)
        return data

    # ------------------------------------------------------------------
    # Step 1: Multi-Horizon Market & Quant Analytics
    # ------------------------------------------------------------------

    @staticmethod
    def _horizon_return(closes: np.ndarray, lookback_bars: int) -> float | None:
        n = closes.size
        if n < 2:
            return None
        if lookback_bars >= n:
            base = float(closes[0])
        else:
            base = float(closes[-(lookback_bars + 1)])
        if base <= 0:
            return None
        return round(((float(closes[-1]) - base) / base) * 100.0, 2)

    @staticmethod
    def _compute_mtf_entry(chart: dict[str, Any] | None) -> dict[str, Any]:
        if chart is None or chart["closes"].size < 16:
            return {
                "trend": "NEUTRAL",
                "rsi": None,
                "ema_21_dist_pct": None,
                "above_ema_55": None,
                "bars": 0 if chart is None else int(chart["closes"].size),
            }
        closes = chart["closes"]
        last_close = float(closes[-1])
        rsi_arr = calc_rsi(closes, 14)
        ema21_arr = calc_ema(closes, 21)
        ema55_arr = calc_ema(closes, 55)

        rsi_val = float(rsi_arr[-1]) if np.isfinite(rsi_arr[-1]) else 50.0
        ema21_val = float(ema21_arr[-1]) if np.isfinite(ema21_arr[-1]) else float(np.mean(closes[-min(21, closes.size) :]))
        ema55_val = float(ema55_arr[-1]) if np.isfinite(ema55_arr[-1]) else float(np.mean(closes[-min(55, closes.size) :]))

        ema21_dist = ((last_close - ema21_val) / ema21_val) * 100.0 if ema21_val > 0 else 0.0
        above_55 = bool(last_close > ema55_val)

        if last_close > ema21_val and (ema21_val >= ema55_val or rsi_val >= 54.0):
            trend = "BULLISH"
        elif last_close < ema21_val and (ema21_val <= ema55_val or rsi_val <= 46.0):
            trend = "BEARISH"
        else:
            trend = "NEUTRAL"

        return {
            "trend": trend,
            "rsi": round(rsi_val, 2),
            "ema_21_dist_pct": round(ema21_dist, 2),
            "above_ema_55": above_55,
            "bars": int(closes.size),
        }

    @staticmethod
    def _align_daily_returns(
        sym_chart: dict[str, Any],
        spy_chart: dict[str, Any] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if spy_chart is None or sym_chart["closes"].size < 20 or spy_chart["closes"].size < 20:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

        sym_by_day: dict[str, float] = {}
        for ts, c in zip(sym_chart["timestamps"], sym_chart["closes"]):
            day = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
            sym_by_day[day] = float(c)

        spy_by_day: dict[str, float] = {}
        for ts, c in zip(spy_chart["timestamps"], spy_chart["closes"]):
            day = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
            spy_by_day[day] = float(c)

        common_days = sorted(set(sym_by_day.keys()) & set(spy_by_day.keys()))
        if len(common_days) < 20:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

        sym_px = np.asarray([sym_by_day[d] for d in common_days], dtype=np.float64)
        spy_px = np.asarray([spy_by_day[d] for d in common_days], dtype=np.float64)
        sym_ret = np.diff(sym_px) / sym_px[:-1]
        spy_ret = np.diff(spy_px) / spy_px[:-1]
        return sym_ret, spy_ret

    def _build_market_and_quant(
        self,
        symbol: str,
        chart_1d: dict[str, Any],
        chart_1h: dict[str, Any] | None,
        chart_15m: dict[str, Any] | None,
        spy_1d: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
        meta = chart_1d["meta"]
        closes = chart_1d["closes"]
        highs = chart_1d["highs"]
        lows = chart_1d["lows"]
        volumes = chart_1d["volumes"]

        inst_type = str(meta.get("instrumentType") or "").upper()
        is_crypto = symbol.endswith("-USD") or inst_type == "CRYPTOCURRENCY"
        annual_days = 365.0 if is_crypto else 252.0

        reg_price = meta.get("regularMarketPrice")
        current_price = float(reg_price) if reg_price is not None and float(reg_price) > 0 else float(closes[-1])
        prev_close = float(closes[-2]) if closes.size >= 2 else current_price
        change_1d_pct = ((current_price - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0

        market_state = _infer_market_state(meta, is_crypto=is_crypto)
        exchange_name = str(meta.get("fullExchangeName") or meta.get("exchangeName") or "US Market")
        currency = str(meta.get("currency") or "USD").upper()
        company_name = str(
            meta.get("longName")
            or meta.get("shortName")
            or (SYMBOL_MAP[symbol].name if symbol in SYMBOL_MAP else symbol)
        ).strip()

        # Multi-horizon returns
        ret_1d = round(change_1d_pct, 2)
        ret_5d = self._horizon_return(closes, 5)
        ret_1m = self._horizon_return(closes, 21)
        ret_3m = self._horizon_return(closes, 63)
        ret_6m = self._horizon_return(closes, 126)
        ret_1y = self._horizon_return(closes, closes.size - 1)

        # Alpha vs SPY
        if symbol == "SPY" or spy_1d is None or spy_1d["closes"].size < 22:
            alpha_1m = 0.0 if symbol == "SPY" else None
            alpha_3m = 0.0 if symbol == "SPY" else None
            alpha_1y = 0.0 if symbol == "SPY" else None
            spy_ret_1m = ret_1m if symbol == "SPY" else None
            spy_ret_3m = ret_3m if symbol == "SPY" else None
            spy_ret_1y = ret_1y if symbol == "SPY" else None
        else:
            spy_closes = spy_1d["closes"]
            spy_ret_1m = self._horizon_return(spy_closes, 21)
            spy_ret_3m = self._horizon_return(spy_closes, 63)
            spy_ret_1y = self._horizon_return(spy_closes, spy_closes.size - 1)
            alpha_1m = round(ret_1m - spy_ret_1m, 2) if (ret_1m is not None and spy_ret_1m is not None) else None
            alpha_3m = round(ret_3m - spy_ret_3m, 2) if (ret_3m is not None and spy_ret_3m is not None) else None
            alpha_1y = round(ret_1y - spy_ret_1y, 2) if (ret_1y is not None and spy_ret_1y is not None) else None

        # Risk & Statistical metrics
        daily_rets = np.diff(closes) / closes[:-1] if closes.size >= 3 else np.empty(0, dtype=np.float64)
        if daily_rets.size >= 10:
            daily_std = float(np.std(daily_rets, ddof=1))
            ann_vol = daily_std * math.sqrt(annual_days)
            annualized_vol_pct = round(ann_vol * 100.0, 2)
            ann_mean_ret = float(np.mean(daily_rets)) * annual_days
            sharpe_1y = round((ann_mean_ret - RISK_FREE_ANNUAL) / ann_vol, 2) if ann_vol > 1e-9 else 0.0
        else:
            annualized_vol_pct = 0.0
            sharpe_1y = 0.0

        # OLS Beta vs SPY
        if symbol == "SPY":
            beta_vs_spy = 1.0
        else:
            sym_aligned, spy_aligned = self._align_daily_returns(chart_1d, spy_1d)
            if sym_aligned.size >= 20:
                spy_var = float(np.var(spy_aligned, ddof=1))
                if spy_var > 1e-12:
                    cov = float(np.cov(sym_aligned, spy_aligned, ddof=1)[0, 1])
                    beta_vs_spy = round(cov / spy_var, 2)
                else:
                    beta_vs_spy = 1.0
            else:
                beta_vs_spy = None

        # Max Drawdown 1Y (positive percentage magnitude)
        running_peak = np.maximum.accumulate(closes)
        drawdowns = (running_peak - closes) / np.where(running_peak > 0, running_peak, 1.0)
        max_drawdown_1y_pct = round(float(np.max(drawdowns)) * 100.0, 2) if drawdowns.size > 0 else 0.0

        # 52-week high/low & range positioning
        meta_hi = meta.get("fiftyTwoWeekHigh")
        meta_lo = meta.get("fiftyTwoWeekLow")
        high_52w = float(max(float(np.max(highs)), float(meta_hi) if meta_hi else 0.0, current_price))
        low_52w_candidates = [float(np.min(lows)), current_price]
        if meta_lo and float(meta_lo) > 0:
            low_52w_candidates.append(float(meta_lo))
        low_52w = float(min(low_52w_candidates))
        range_52w_pct = (
            round(_clamp(((current_price - low_52w) / (high_52w - low_52w)) * 100.0, 0.0, 100.0), 2)
            if high_52w > low_52w
            else 50.0
        )

        # Dollar volume & volume surge
        vol_window = min(20, closes.size)
        dollar_vols = closes[-vol_window:] * volumes[-vol_window:]
        avg_dollar_vol_20d = round(float(np.mean(dollar_vols)), 2) if dollar_vols.size > 0 else 0.0

        valid_vols = volumes[-vol_window:]
        avg_vol_20d = float(np.mean(valid_vols)) if valid_vols.size > 0 else 0.0
        latest_vol = float(volumes[-1]) if volumes.size > 0 else 0.0
        if latest_vol <= 0 and volumes.size >= 2:
            latest_vol = float(volumes[-2])
        volume_surge_ratio = round(latest_vol / avg_vol_20d, 2) if avg_vol_20d > 0 else 1.0

        # Daily ATR(14) for risk-disciplined trade plan
        atr_arr = calc_atr(highs, lows, closes, period=14)
        atr_14 = float(atr_arr[-1]) if atr_arr.size > 0 and np.isfinite(atr_arr[-1]) else current_price * 0.025
        atr_14_pct = round((atr_14 / current_price) * 100.0, 2) if current_price > 0 else 2.5

        # Technical Pivots & Moving Averages
        sma50_arr = calc_sma(closes, 50)
        sma200_arr = calc_sma(closes, 200)
        sma_50 = round(float(sma50_arr[-1]), 2) if sma50_arr.size > 0 and np.isfinite(sma50_arr[-1]) else None
        sma_200 = round(float(sma200_arr[-1]), 2) if sma200_arr.size > 0 and np.isfinite(sma200_arr[-1]) else None
        price_vs_sma_50_pct = round(((current_price - sma_50) / sma_50) * 100.0, 2) if sma_50 else None
        price_vs_sma_200_pct = round(((current_price - sma_200) / sma_200) * 100.0, 2) if sma_200 else None
        golden_cross = bool(sma_50 > sma_200) if (sma_50 is not None and sma_200 is not None) else None

        win20 = min(20, lows.size)
        win60 = min(60, lows.size)
        support_20d = round(float(np.min(lows[-win20:])), 2)
        resistance_20d = round(float(np.max(highs[-win20:])), 2)
        support_60d = round(float(np.min(lows[-win60:])), 2)
        resistance_60d = round(float(np.max(highs[-win60:])), 2)

        mtf_matrix = {
            "15m": self._compute_mtf_entry(chart_15m),
            "1h": self._compute_mtf_entry(chart_1h),
            "1d": self._compute_mtf_entry(chart_1d),
        }

        market_data = {
            "symbol": symbol,
            "company_name": company_name,
            "current_price": round(current_price, 4 if current_price < 10 else 2),
            "prev_close": round(prev_close, 4 if prev_close < 10 else 2),
            "change_1d_pct": ret_1d,
            "market_state": market_state,
            "exchange_name": exchange_name,
            "currency": currency,
            "instrument_type": inst_type or ("CRYPTOCURRENCY" if is_crypto else "EQUITY"),
        }

        quant_metrics = {
            "ret_1d": ret_1d,
            "ret_5d": ret_5d,
            "ret_1m": ret_1m,
            "ret_3m": ret_3m,
            "ret_6m": ret_6m,
            "ret_1y": ret_1y,
            "spy_ret_1m": spy_ret_1m,
            "spy_ret_3m": spy_ret_3m,
            "spy_ret_1y": spy_ret_1y,
            "alpha_vs_spy_1m": alpha_1m,
            "alpha_vs_spy_3m": alpha_3m,
            "alpha_vs_spy_1y": alpha_1y,
            "beta_vs_spy": beta_vs_spy,
            "annualized_vol_pct": annualized_vol_pct,
            "sharpe_1y": sharpe_1y,
            "max_drawdown_1y_pct": max_drawdown_1y_pct,
            "high_52w": round(high_52w, 2),
            "low_52w": round(low_52w, 2),
            "range_52w_pct": range_52w_pct,
            "avg_dollar_vol_20d": avg_dollar_vol_20d,
            "volume_surge_ratio": volume_surge_ratio,
            "atr_14_daily": round(atr_14, 4 if current_price < 10 else 2),
            "atr_14_pct": atr_14_pct,
        }

        technicals = {
            "sma_50": sma_50,
            "sma_200": sma_200,
            "price_vs_sma_50_pct": price_vs_sma_50_pct,
            "price_vs_sma_200_pct": price_vs_sma_200_pct,
            "golden_cross": golden_cross,
            "support_20d": support_20d,
            "resistance_20d": resistance_20d,
            "support_60d": support_60d,
            "resistance_60d": resistance_60d,
            "mtf_matrix": mtf_matrix,
        }

        return market_data, quant_metrics, technicals, mtf_matrix

    # ------------------------------------------------------------------
    # Step 2: Official U.S. SEC EDGAR Filings & XBRL Fundamentals
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_recent_filings(submissions: dict[str, Any], cik10: str) -> list[dict[str, Any]]:
        recent = (submissions.get("filings") or {}).get("recent") or {}
        forms = recent.get("form") or []
        filing_dates = recent.get("filingDate") or []
        report_dates = recent.get("reportDate") or []
        accns = recent.get("accessionNumber") or []
        primary_docs = recent.get("primaryDocument") or []
        descriptions = recent.get("primaryDocDescription") or []

        n = min(len(forms), len(filing_dates), len(accns), len(primary_docs))
        cik_int = int(cik10)

        major_filings: list[dict[str, Any]] = []
        form4_filings: list[dict[str, Any]] = []

        for i in range(n):
            form = str(forms[i] or "").strip().upper()
            if form not in TRACKED_FILING_FORMS:
                continue
            accn = str(accns[i] or "").strip()
            doc = str(primary_docs[i] or "").strip()
            if not accn or not doc:
                continue
            # Strip XSL viewer prefix if SEC includes one (e.g. "xslF345X05/form4.xml")
            clean_doc = doc.split("/")[-1] if "/" in doc and form != "4" else doc
            accn_nodash = accn.replace("-", "")
            url = SEC_ARCHIVE_URL.format(cik_int=cik_int, accn_nodash=accn_nodash, doc=clean_doc)
            desc = str(descriptions[i] or "").strip() if i < len(descriptions) else ""
            if not desc:
                desc = {
                    "10-K": "Annual Report",
                    "10-Q": "Quarterly Report",
                    "8-K": "Current Material Event Report",
                    "20-F": "Annual Report (Foreign Private Issuer)",
                    "6-K": "Current Report (Foreign Private Issuer)",
                    "4": "Insider Ownership Transaction (Form 4)",
                }.get(form, f"SEC Form {form}")

            item = {
                "form": form,
                "filing_date": str(filing_dates[i] or ""),
                "report_date": str(report_dates[i] or "") if i < len(report_dates) else "",
                "description": desc,
                "accession_number": accn,
                "url": url,
            }
            if form in MAJOR_FILING_FORMS:
                if len(major_filings) < 6:
                    major_filings.append(item)
            elif len(form4_filings) < 3:
                form4_filings.append(item)

            if len(major_filings) >= 6 and len(form4_filings) >= 3:
                break

        # Combine up to 6 major filings + up to 2 Form 4s (max 8 total), sorted newest-first
        combined = major_filings[:6] + form4_filings[: max(0, 8 - len(major_filings[:6]))]
        if len(combined) < 8:
            extra = [f for f in form4_filings if f not in combined]
            combined.extend(extra[: 8 - len(combined)])
        combined.sort(key=lambda x: x["filing_date"], reverse=True)
        return combined[:8]

    @staticmethod
    def _collect_xbrl_records(
        facts: dict[str, Any],
        tag_candidates: list[tuple[str, str]],
        unit_preferences: tuple[str, ...],
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Merge XBRL fact records across candidate taxonomy/tag pairs in a consistent unit."""
        by_unit: dict[str, list[dict[str, Any]]] = {}

        for priority_idx, (taxonomy, tag) in enumerate(tag_candidates):
            concept = (facts.get(taxonomy) or {}).get(tag)
            if not isinstance(concept, dict):
                continue
            units_dict = concept.get("units") or {}
            for unit_key, entries in units_dict.items():
                if not isinstance(entries, list) or not entries:
                    continue
                bucket = by_unit.setdefault(unit_key, [])
                for rec in entries:
                    val = rec.get("val")
                    end_s = rec.get("end")
                    if val is None or not end_s:
                        continue
                    try:
                        val_f = float(val)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(val_f):
                        continue
                    bucket.append(
                        {
                            "start": rec.get("start"),
                            "end": str(end_s)[:10],
                            "val": val_f,
                            "filed": str(rec.get("filed") or ""),
                            "form": str(rec.get("form") or "").upper(),
                            "fp": str(rec.get("fp") or "").upper(),
                            "fy": rec.get("fy"),
                            "accn": str(rec.get("accn") or ""),
                            "priority": priority_idx,
                        }
                    )

        if not by_unit:
            return [], None

        # Choose preferred unit with the most recent end date
        best_unit: str | None = None
        best_key: tuple[str, int] = ("", -999)
        for u, recs in by_unit.items():
            latest_end = max(r["end"] for r in recs)
            pref_rank = -unit_preferences.index(u) if u in unit_preferences else -100
            cand_key = (latest_end[:4], pref_rank)
            if cand_key > best_key:
                best_key = cand_key
                best_unit = u

        assert best_unit is not None
        return by_unit[best_unit], best_unit

    @staticmethod
    def _extract_flow_metric(
        records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Compute exact TTM/Annual value and YoY growth from XBRL duration records."""
        if not records:
            return {
                "value": None,
                "latest_fy": None,
                "prior_fy": None,
                "yoy_growth_pct": None,
                "period_label": None,
                "end_date": None,
            }

        # Prefer official periodic SEC filings (10-K/10-Q/20-F/40-F/6-K) over proxy/misc filings (e.g. DEF 14A)
        periodic_records = [r for r in records if r.get("form") in PERIODIC_FORMS]
        working_records = periodic_records if periodic_records else records

        # Deduplicate by (start, end), keeping latest filed (then higher tag priority)
        dedup: dict[tuple[str, str], dict[str, Any]] = {}
        for r in working_records:
            s_str = r.get("start")
            e_str = r.get("end")
            if not s_str or not e_str:
                continue
            sd = _parse_iso_date(s_str)
            ed = _parse_iso_date(e_str)
            if sd is None or ed is None or ed <= sd:
                continue
            days = (ed - sd).days
            if days < 60 or days > 400:
                continue
            key = (s_str[:10], e_str[:10])
            existing = dedup.get(key)
            if existing is None or (r["filed"], -r["priority"]) > (existing["filed"], -existing["priority"]):
                dedup[key] = {**r, "start_d": sd, "end_d": ed, "days": days}

        all_recs = list(dedup.values())
        if not all_recs:
            return {
                "value": None,
                "latest_fy": None,
                "prior_fy": None,
                "yoy_growth_pct": None,
                "period_label": None,
                "end_date": None,
            }

        annuals = [
            r for r in all_recs if 330 <= r["days"] <= 395 and (r["form"] in ANNUAL_FORMS or r["fp"] == "FY")
        ]
        if not annuals:
            annuals = [r for r in all_recs if 330 <= r["days"] <= 395]
        annuals.sort(key=lambda r: (r["end_d"], r["filed"]), reverse=True)

        # Deduplicate annuals by calendar/fiscal end-year (~1 year apart)
        distinct_annuals: list[dict[str, Any]] = []
        for r in annuals:
            if not distinct_annuals or (distinct_annuals[-1]["end_d"] - r["end_d"]).days >= 300:
                distinct_annuals.append(r)

        latest_fy = distinct_annuals[0] if distinct_annuals else None
        prior_fy = distinct_annuals[1] if len(distinct_annuals) >= 2 else None

        # Check for post-FY YTD / Q1 cumulative periods to compute exact institutional TTM:
        # TTM = Latest_FY + Current_YTD - Prior_Year_Matching_YTD
        ttm_val: float | None = None
        ttm_end: str | None = None
        period_label: str | None = None
        yoy_growth_pct: float | None = None

        if latest_fy is not None:
            fy_end = latest_fy["end_d"]
            ytd_candidates = [
                r
                for r in all_recs
                if r["end_d"] > fy_end
                and 70 <= r["days"] <= 295
                and abs((r["start_d"] - fy_end).days) <= 15
            ]
            if ytd_candidates:
                ytd_candidates.sort(key=lambda r: (r["end_d"], r["days"], r["filed"]), reverse=True)
                curr_ytd = ytd_candidates[0]

                # Match prior-year same-length YTD (prefer same accession number for split consistency)
                prior_matches = [
                    r
                    for r in all_recs
                    if abs(r["days"] - curr_ytd["days"]) <= 18
                    and 340 <= (curr_ytd["end_d"] - r["end_d"]).days <= 390
                ]
                if prior_matches:
                    prior_matches.sort(
                        key=lambda r: (
                            1 if r["accn"] and r["accn"] == curr_ytd["accn"] else 0,
                            r["filed"],
                            -r["priority"],
                        ),
                        reverse=True,
                    )
                    prior_ytd = prior_matches[0]
                    ttm_val = latest_fy["val"] + curr_ytd["val"] - prior_ytd["val"]
                    ttm_end = curr_ytd["end"]
                    period_label = f"TTM ({curr_ytd['fp'] or 'Q'} {curr_ytd['end'][:7]})"
                    if abs(prior_ytd["val"]) > 1e-9:
                        yoy_growth_pct = round(
                            ((curr_ytd["val"] - prior_ytd["val"]) / abs(prior_ytd["val"])) * 100.0,
                            2,
                        )

            if ttm_val is None:
                ttm_val = latest_fy["val"]
                ttm_end = latest_fy["end"]
                period_label = f"FY ({latest_fy['end'][:4]})"

            if yoy_growth_pct is None and prior_fy is not None and abs(prior_fy["val"]) > 1e-9:
                yoy_growth_pct = round(
                    ((latest_fy["val"] - prior_fy["val"]) / abs(prior_fy["val"])) * 100.0,
                    2,
                )
        else:
            # Fallback: sum 4 most recent non-overlapping quarters
            quarters = [r for r in all_recs if 70 <= r["days"] <= 115]
            quarters.sort(key=lambda r: (r["end_d"], r["filed"]), reverse=True)
            picked: list[dict[str, Any]] = []
            for q in quarters:
                if not picked or (picked[-1]["end_d"] - q["end_d"]).days >= 70:
                    picked.append(q)
                if len(picked) == 4:
                    break
            if len(picked) == 4:
                ttm_val = sum(q["val"] for q in picked)
                ttm_end = picked[0]["end"]
                period_label = f"TTM (4Q {picked[0]['end'][:7]})"
            else:
                all_recs.sort(key=lambda r: (r["end_d"], r["filed"]), reverse=True)
                ttm_val = all_recs[0]["val"]
                ttm_end = all_recs[0]["end"]
                period_label = f"{all_recs[0]['fp'] or 'Period'} ({all_recs[0]['end'][:7]})"

        return {
            "value": round(ttm_val, 4) if ttm_val is not None else None,
            "latest_fy": round(latest_fy["val"], 4) if latest_fy is not None else None,
            "prior_fy": round(prior_fy["val"], 4) if prior_fy is not None else None,
            "yoy_growth_pct": yoy_growth_pct,
            "period_label": period_label,
            "end_date": ttm_end,
        }

    @staticmethod
    def _extract_instant_metric(records: list[dict[str, Any]]) -> tuple[float | None, str | None]:
        """Extract latest balance-sheet/instant XBRL value (by most recent end date, then filed)."""
        if not records:
            return None, None
        periodic = [r for r in records if r.get("form") in PERIODIC_FORMS]
        pool = periodic if periodic else records
        valid = [r for r in pool if _parse_iso_date(r.get("end")) is not None]
        if not valid:
            return None, None
        valid.sort(key=lambda r: (r["end"], r["filed"], -r["priority"]), reverse=True)
        top = valid[0]
        return float(top["val"]), str(top["end"])

    async def _fetch_sec_fundamentals(
        self,
        symbol: str,
        current_price: float,
        price_currency: str,
        instrument_type: str,
        eur_usd_rate: float,
    ) -> dict[str, Any]:
        is_crypto = symbol.endswith("-USD") or instrument_type == "CRYPTOCURRENCY"
        is_etf = instrument_type == "ETF" or symbol in KNOWN_ETFS

        if is_crypto:
            return {
                "available": False,
                "asset_classification": "CRYPTO",
                "note": "Digital asset / cryptocurrency — U.S. SEC EDGAR corporate filings N/A.",
                "cik": None,
                "company_name": SYMBOL_MAP[symbol].name if symbol in SYMBOL_MAP else symbol,
                "sic": None,
                "sic_description": None,
                "fiscal_year_end": None,
                "exchanges": [],
                "reporting_currency": "USD",
                "filings": [],
                "metrics": {},
            }

        ticker_map = await self._load_sec_ticker_map()
        sec_entry = self._lookup_sec_entry(symbol, ticker_map)
        if sec_entry is None:
            classification = "ETF" if is_etf else "NON_SEC_EQUITY"
            return {
                "available": False,
                "asset_classification": classification,
                "note": (
                    "Exchange-Traded Fund (ETF) — SEC XBRL operating fundamentals N/A."
                    if is_etf
                    else f"No U.S. SEC EDGAR CIK found for {symbol}; evaluated via market quant & news."
                ),
                "cik": None,
                "company_name": SYMBOL_MAP[symbol].name if symbol in SYMBOL_MAP else symbol,
                "sic": None,
                "sic_description": None,
                "fiscal_year_end": None,
                "exchanges": [],
                "reporting_currency": price_currency,
                "filings": [],
                "metrics": {},
            }

        cik10 = sec_entry["cik"]
        sub_url = SEC_SUBMISSIONS_URL.format(cik=cik10)
        cf_url = SEC_COMPANYFACTS_URL.format(cik=cik10)

        if is_etf:
            submissions = await self._sec_get_json(sub_url)
            company_name = (
                str(submissions.get("name") or "").strip()
                if isinstance(submissions, dict)
                else sec_entry.get("title") or symbol
            )
            return {
                "available": False,
                "asset_classification": "ETF",
                "note": "Exchange-Traded Fund (ETF) — SEC XBRL corporate operating fundamentals N/A; evaluated via quant momentum, relative strength, risk discipline, and news flow.",
                "cik": cik10,
                "company_name": company_name,
                "sic": str((submissions or {}).get("sic") or "") or None,
                "sic_description": str((submissions or {}).get("sicDescription") or "") or None,
                "fiscal_year_end": str((submissions or {}).get("fiscalYearEnd") or "") or None,
                "exchanges": list((submissions or {}).get("exchanges") or []),
                "reporting_currency": price_currency,
                "filings": [],
                "metrics": {},
            }

        submissions, companyfacts = await asyncio.gather(
            self._sec_get_json(sub_url),
            self._sec_get_json(cf_url),
        )

        company_name = (
            str((submissions or {}).get("name") or "").strip()
            or sec_entry.get("title")
            or symbol
        )
        sic = str((submissions or {}).get("sic") or "").strip() or None
        sic_desc = str((submissions or {}).get("sicDescription") or "").strip() or None
        fye = str((submissions or {}).get("fiscalYearEnd") or "").strip() or None
        exchanges = [str(e) for e in ((submissions or {}).get("exchanges") or []) if e]
        entity_type = str((submissions or {}).get("entityType") or "operating")
        filings = self._extract_recent_filings(submissions, cik10) if isinstance(submissions, dict) else []

        if not isinstance(companyfacts, dict) or not companyfacts.get("facts"):
            return {
                "available": False,
                "asset_classification": "ETF" if entity_type != "operating" else "EQUITY",
                "note": "SEC EDGAR XBRL companyfacts unavailable for this issuer.",
                "cik": cik10,
                "company_name": company_name,
                "sic": sic,
                "sic_description": sic_desc,
                "fiscal_year_end": fye,
                "exchanges": exchanges,
                "reporting_currency": price_currency,
                "filings": filings,
                "metrics": {},
            }

        facts = companyfacts["facts"]

        # 1. Revenue
        rev_recs, rev_unit = self._collect_xbrl_records(
            facts,
            [
                ("us-gaap", "Revenues"),
                ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
                ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"),
                ("us-gaap", "SalesRevenueNet"),
                ("us-gaap", "SalesRevenueGoodsNet"),
                ("ifrs-full", "Revenue"),
            ],
            PREFERRED_CURRENCIES,
        )
        rev_data = self._extract_flow_metric(rev_recs)

        # 2. Net Income
        ni_recs, ni_unit = self._collect_xbrl_records(
            facts,
            [
                ("us-gaap", "NetIncomeLoss"),
                ("us-gaap", "ProfitLoss"),
                ("ifrs-full", "ProfitLoss"),
                ("ifrs-full", "ProfitLossAttributableToOwnersOfParent"),
            ],
            PREFERRED_CURRENCIES,
        )
        ni_data = self._extract_flow_metric(ni_recs)

        # 3. Operating Income
        op_recs, _ = self._collect_xbrl_records(
            facts,
            [
                ("us-gaap", "OperatingIncomeLoss"),
                ("ifrs-full", "ProfitLossFromOperatingActivities"),
            ],
            PREFERRED_CURRENCIES,
        )
        op_data = self._extract_flow_metric(op_recs)

        # 4. Cash & Equivalents
        cash_recs, cash_unit = self._collect_xbrl_records(
            facts,
            [
                ("us-gaap", "CashAndCashEquivalentsAtCarryingValue"),
                ("ifrs-full", "CashAndCashEquivalents"),
                ("us-gaap", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"),
            ],
            PREFERRED_CURRENCIES,
        )
        cash_val, cash_date = self._extract_instant_metric(cash_recs)

        # 5. Total Debt (Noncurrent + contemporaneous Current)
        lt_debt_recs, _ = self._collect_xbrl_records(
            facts,
            [
                ("us-gaap", "LongTermDebtNoncurrent"),
                ("us-gaap", "LongTermDebt"),
                ("ifrs-full", "NoncurrentFinancialLiabilities"),
                ("ifrs-full", "NoncurrentBorrowings"),
            ],
            PREFERRED_CURRENCIES,
        )
        lt_debt_val, lt_debt_date = self._extract_instant_metric(lt_debt_recs)

        curr_debt_recs, _ = self._collect_xbrl_records(
            facts,
            [
                ("us-gaap", "DebtCurrent"),
                ("us-gaap", "LongTermDebtCurrent"),
                ("us-gaap", "ShortTermBorrowings"),
                ("ifrs-full", "CurrentBorrowings"),
            ],
            PREFERRED_CURRENCIES,
        )
        curr_debt_val, curr_debt_date = self._extract_instant_metric(curr_debt_recs)

        total_debt: float | None = None
        if lt_debt_val is not None:
            total_debt = max(0.0, lt_debt_val)
            if curr_debt_val is not None and curr_debt_date and lt_debt_date:
                d_lt = _parse_iso_date(lt_debt_date)
                d_cur = _parse_iso_date(curr_debt_date)
                if d_lt and d_cur and abs((d_lt - d_cur).days) <= 180:
                    total_debt += max(0.0, curr_debt_val)
        elif curr_debt_val is not None:
            total_debt = max(0.0, curr_debt_val)

        # 6. Diluted EPS
        eps_recs, eps_unit = self._collect_xbrl_records(
            facts,
            [
                ("us-gaap", "EarningsPerShareDiluted"),
                ("ifrs-full", "DilutedEarningsLossPerShare"),
            ],
            PREFERRED_EPS_UNITS,
        )
        eps_data = self._extract_flow_metric(eps_recs)

        # 7. Shares Outstanding
        shares_recs, _ = self._collect_xbrl_records(
            facts,
            [
                ("dei", "EntityCommonStockSharesOutstanding"),
                ("us-gaap", "CommonStockSharesOutstanding"),
                ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"),
                ("ifrs-full", "WeightedAverageShares"),
            ],
            ("shares",),
        )
        shares_val, shares_date = self._extract_instant_metric(shares_recs)
        if shares_val is None or shares_val <= 0:
            # Fallback to flow metric (WeightedAverageNumberOfDilutedSharesOutstanding is duration)
            dil_recs, _ = self._collect_xbrl_records(
                facts,
                [
                    ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"),
                    ("ifrs-full", "WeightedAverageShares"),
                ],
                ("shares",),
            )
            if dil_recs:
                dil_recs.sort(key=lambda r: (r["end"], r["filed"]), reverse=True)
                shares_val = float(dil_recs[0]["val"])
                shares_date = dil_recs[0]["end"]

        reporting_currency = (rev_unit or ni_unit or cash_unit or "USD").upper()
        # FX factor from reporting_currency -> USD
        fx_to_usd = 1.0
        if reporting_currency == "EUR":
            fx_to_usd = max(0.5, float(eur_usd_rate))
        elif reporting_currency == "GBP":
            fx_to_usd = max(0.5, float(eur_usd_rate) * 1.17)

        revenue = rev_data["value"]
        net_income = ni_data["value"]
        operating_income = op_data["value"]
        diluted_eps = eps_data["value"]

        net_profit_margin_pct = (
            round((net_income / revenue) * 100.0, 2)
            if (revenue is not None and revenue > 0 and net_income is not None)
            else None
        )
        operating_margin_pct = (
            round((operating_income / revenue) * 100.0, 2)
            if (revenue is not None and revenue > 0 and operating_income is not None)
            else None
        )

        # Implied Market Cap (USD) & Trailing P/E
        market_cap_usd: float | None = None
        if shares_val is not None and shares_val > 0 and current_price > 0:
            price_usd = current_price * (fx_to_usd if price_currency == "EUR" else 1.0)
            market_cap_usd = round(price_usd * shares_val, 2)

        trailing_pe: float | None = None
        if market_cap_usd is not None and net_income is not None and net_income > 0:
            net_income_usd = net_income * fx_to_usd
            pe_calc = market_cap_usd / net_income_usd
            if 0.5 < pe_calc < 500.0:
                trailing_pe = round(pe_calc, 2)
        if trailing_pe is None and diluted_eps is not None and diluted_eps > 0 and current_price > 0:
            eps_ccy = (eps_unit or f"{reporting_currency}/shares").split("/")[0].upper()
            eps_fx = max(0.5, float(eur_usd_rate)) if eps_ccy == "EUR" else 1.0
            eps_usd = diluted_eps * eps_fx
            pe_calc = current_price / eps_usd
            if 0.5 < pe_calc < 500.0:
                trailing_pe = round(pe_calc, 2)

        price_to_sales: float | None = None
        if market_cap_usd is not None and revenue is not None and revenue > 0:
            rev_usd = revenue * fx_to_usd
            ps_calc = market_cap_usd / rev_usd
            if 0.05 < ps_calc < 200.0:
                price_to_sales = round(ps_calc, 2)

        net_cash: float | None = None
        cash_to_debt_ratio: float | None = None
        if cash_val is not None and total_debt is not None:
            net_cash = round(cash_val - total_debt, 2)
            if total_debt > 0:
                cash_to_debt_ratio = round(cash_val / total_debt, 2)
            else:
                cash_to_debt_ratio = 99.0

        has_core_data = any(x is not None for x in (revenue, net_income, operating_income, cash_val))

        return {
            "available": bool(has_core_data),
            "asset_classification": "EQUITY",
            "note": (
                f"Official U.S. SEC EDGAR XBRL audited financials ({reporting_currency}, {rev_data['period_label'] or 'latest filing'})."
                if has_core_data
                else "SEC EDGAR issuer located, but XBRL financial statements are sparse."
            ),
            "cik": cik10,
            "company_name": company_name,
            "sic": sic,
            "sic_description": sic_desc,
            "fiscal_year_end": fye,
            "exchanges": exchanges,
            "reporting_currency": reporting_currency,
            "filings": filings,
            "metrics": {
                "revenue": round(revenue, 2) if revenue is not None else None,
                "revenue_latest_fy": round(rev_data["latest_fy"], 2) if rev_data["latest_fy"] is not None else None,
                "revenue_yoy_growth_pct": rev_data["yoy_growth_pct"],
                "revenue_period": rev_data["period_label"],
                "revenue_end_date": rev_data["end_date"],
                "net_income": round(net_income, 2) if net_income is not None else None,
                "net_income_yoy_growth_pct": ni_data["yoy_growth_pct"],
                "net_profit_margin_pct": net_profit_margin_pct,
                "operating_income": round(operating_income, 2) if operating_income is not None else None,
                "operating_margin_pct": operating_margin_pct,
                "cash_and_equivalents": round(cash_val, 2) if cash_val is not None else None,
                "cash_end_date": cash_date,
                "total_debt": round(total_debt, 2) if total_debt is not None else None,
                "net_cash": net_cash,
                "cash_to_debt_ratio": cash_to_debt_ratio,
                "diluted_eps": round(diluted_eps, 2) if diluted_eps is not None else None,
                "shares_outstanding": round(shares_val, 0) if shares_val is not None else None,
                "shares_end_date": shares_date,
                "market_cap_usd": market_cap_usd,
                "trailing_pe": trailing_pe,
                "price_to_sales": price_to_sales,
            },
        }

    # ------------------------------------------------------------------
    # Step 3: Live Ticker-Specific News & NLP Sentiment
    # ------------------------------------------------------------------

    async def _fetch_ticker_news(
        self,
        symbol: str,
        news_engine: NewsSentimentEngine | None,
    ) -> dict[str, Any]:
        scorer = news_engine if news_engine is not None else self._fallback_news_engine
        client = self._get_yf_client()

        live_items: list[NewsItem] = []
        try:
            resp = await client.get(
                YAHOO_RSS_URL,
                params={"s": symbol, "region": "US", "lang": "en-US"},
            )
            if resp.status_code == 200 and resp.text:
                live_items = scorer._parse_feed_xml(resp.text, source="Yahoo Finance")
                for item in live_items:
                    if symbol not in item.symbols:
                        item.symbols.append(symbol)
        except Exception as exc:
            logger.warning("Yahoo ticker RSS fetch failed for %s: %s", symbol, exc)

        # Merge with cached headlines from NewsSentimentEngine if supplied
        merged_by_id: dict[str, NewsItem] = {item.id: item for item in live_items}
        if news_engine is not None:
            for cached in news_engine.get_news(symbol=symbol, limit=25):
                if cached.id not in merged_by_id:
                    merged_by_id[cached.id] = cached

        ordered = sorted(merged_by_id.values(), key=lambda x: x.published_at, reverse=True)

        # Time-decayed sentiment aggregation (same half-life model as NewsSentimentEngine)
        now = time.time()
        ln2 = math.log(2.0)
        impact_weights = {"HIGH": 1.5, "MEDIUM": 1.0, "LOW": 0.65}
        w_sum = 0.0
        score_num = 0.0
        for item in ordered[:30]:
            age_h = max(0.0, (now - item.published_at) / 3600.0)
            decay = math.exp(-ln2 * age_h / 24.0)  # 24h half-life for multi-day research horizon
            w = decay * max(0.25, item.confidence) * impact_weights.get(item.impact, 1.0)
            w_sum += w
            score_num += w * item.sentiment_score
        agg_score = round(_clamp(score_num / w_sum, -1.0, 1.0), 4) if w_sum > 0 else 0.0

        def _serialize_news(item: NewsItem) -> dict[str, Any]:
            return {
                "id": item.id,
                "title": item.title,
                "source": item.source,
                "url": item.url,
                "published_at": item.published_at,
                "sentiment_score": round(float(item.sentiment_score), 3),
                "confidence": round(float(item.confidence), 3),
                "impact": item.impact,
                "category": item.category,
                "matched_terms": list(item.matched_terms[:6]),
            }

        bullish = sorted(
            [item for item in ordered if item.sentiment_score >= 0.08],
            key=lambda x: (x.sentiment_score, x.published_at),
            reverse=True,
        )[:4]
        bearish = sorted(
            [item for item in ordered if item.sentiment_score <= -0.08],
            key=lambda x: (x.sentiment_score, -x.published_at),
        )[:4]

        return {
            "news_sentiment_score": agg_score,
            "article_count": len(ordered),
            "bullish_catalysts": [_serialize_news(i) for i in bullish],
            "bearish_risks": [_serialize_news(i) for i in bearish],
            "recent_headlines": [_serialize_news(i) for i in ordered[:10]],
            "_raw_items": ordered[:8],
        }

    # ------------------------------------------------------------------
    # Step 5: 4-Pillar Composite Scoring, Bull/Bear Case & Trade Plan
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_pillar_scores(
        market_data: dict[str, Any],
        quant: dict[str, Any],
        technicals: dict[str, Any],
        sec: dict[str, Any],
        news: dict[str, Any],
        signal: CompositeSignal | None,
    ) -> tuple[dict[str, float], float, str]:
        # Pillar 1: Fundamental Quality (0-100)
        if sec.get("available"):
            m = sec["metrics"]
            fund = 42.0
            rev_g = m.get("revenue_yoy_growth_pct")
            if rev_g is not None:
                if rev_g >= 40:
                    fund += 24.0
                elif rev_g >= 20:
                    fund += 19.0
                elif rev_g >= 10:
                    fund += 13.0
                elif rev_g >= 3:
                    fund += 7.0
                elif rev_g >= 0:
                    fund += 2.0
                elif rev_g >= -10:
                    fund -= 8.0
                else:
                    fund -= 16.0

            op_m = m.get("operating_margin_pct")
            if op_m is not None:
                if op_m >= 30:
                    fund += 16.0
                elif op_m >= 20:
                    fund += 12.0
                elif op_m >= 10:
                    fund += 7.0
                elif op_m > 0:
                    fund += 2.0
                else:
                    fund -= 12.0

            net_m = m.get("net_profit_margin_pct")
            if net_m is not None:
                if net_m >= 25:
                    fund += 12.0
                elif net_m >= 15:
                    fund += 8.0
                elif net_m >= 5:
                    fund += 4.0
                elif net_m < 0:
                    fund -= 12.0

            c2d = m.get("cash_to_debt_ratio")
            if c2d is not None:
                if c2d >= 1.5:
                    fund += 8.0
                elif c2d >= 0.75:
                    fund += 4.0
                elif c2d < 0.25:
                    fund -= 6.0

            fundamental_quality = round(_clamp(fund, 5.0, 99.0), 1)
        else:
            fundamental_quality = 55.0

        # Pillar 2: Momentum & Relative Strength (0-100)
        mom = 50.0
        for key, weight, cap in (
            ("alpha_vs_spy_1m", 0.55, 10.0),
            ("alpha_vs_spy_3m", 0.45, 12.0),
            ("alpha_vs_spy_1y", 0.25, 14.0),
        ):
            val = quant.get(key)
            if val is not None:
                mom += _clamp(float(val) * weight, -cap, cap)

        # If SPY itself, reward absolute trend returns moderately
        if market_data["symbol"] == "SPY":
            for key, weight, cap in (("ret_1m", 0.7, 8.0), ("ret_3m", 0.5, 10.0), ("ret_1y", 0.4, 12.0)):
                val = quant.get(key)
                if val is not None:
                    mom += _clamp(float(val) * weight, -cap, cap)

        if technicals.get("price_vs_sma_50_pct") is not None:
            mom += 6.0 if technicals["price_vs_sma_50_pct"] > 0 else -6.0
        if technicals.get("price_vs_sma_200_pct") is not None:
            mom += 7.0 if technicals["price_vs_sma_200_pct"] > 0 else -7.0
        if technicals.get("golden_cross") is True:
            mom += 5.0
        elif technicals.get("golden_cross") is False:
            mom -= 5.0

        mtf = technicals.get("mtf_matrix") or {}
        bull_tf = sum(1 for tf in mtf.values() if tf.get("trend") == "BULLISH")
        bear_tf = sum(1 for tf in mtf.values() if tf.get("trend") == "BEARISH")
        mom += (bull_tf - bear_tf) * 4.5
        momentum_rs = round(_clamp(mom, 5.0, 99.0), 1)

        # Pillar 3: Catalyst & News Sentiment (0-100)
        sent_score = float(news.get("news_sentiment_score") or 0.0)
        cat = 50.0 + sent_score * 38.0
        cat_asym = len(news.get("bullish_catalysts") or []) - len(news.get("bearish_risks") or [])
        cat += _clamp(cat_asym * 3.0, -10.0, 10.0)
        if signal is not None:
            cat += _clamp(signal.composite_score * 0.12, -10.0, 10.0)
        catalyst_sentiment = round(_clamp(cat, 5.0, 99.0), 1)

        # Pillar 4: Risk Discipline & Valuation Sanity (0-100)
        risk_sc = 66.0
        vol = float(quant.get("annualized_vol_pct") or 0.0)
        if vol <= 20.0:
            risk_sc += 10.0
        elif vol <= 32.0:
            risk_sc += 4.0
        elif vol > 55.0:
            risk_sc -= 16.0
        elif vol > 40.0:
            risk_sc -= 8.0

        dd = float(quant.get("max_drawdown_1y_pct") or 0.0)
        if dd <= 12.0:
            risk_sc += 10.0
        elif dd <= 22.0:
            risk_sc += 4.0
        elif dd > 45.0:
            risk_sc -= 18.0
        elif dd > 30.0:
            risk_sc -= 10.0

        sharpe = float(quant.get("sharpe_1y") or 0.0)
        if sharpe >= 1.2:
            risk_sc += 10.0
        elif sharpe >= 0.5:
            risk_sc += 5.0
        elif sharpe < -0.3:
            risk_sc -= 10.0

        beta = quant.get("beta_vs_spy")
        if beta is not None and abs(float(beta)) > 1.85:
            risk_sc -= 6.0

        pe = (sec.get("metrics") or {}).get("trailing_pe") if sec.get("available") else None
        if pe is not None:
            if 10.0 <= pe <= 35.0:
                risk_sc += 6.0
            elif pe > 75.0:
                risk_sc -= 10.0
            elif pe > 50.0:
                risk_sc -= 4.0

        rng52 = float(quant.get("range_52w_pct") or 50.0)
        rsi_1d = (mtf.get("1d") or {}).get("rsi")
        if rng52 > 95.0 and rsi_1d is not None and rsi_1d > 75.0:
            risk_sc -= 6.0

        risk_discipline = round(_clamp(risk_sc, 5.0, 99.0), 1)

        pillars = {
            "fundamental_quality": fundamental_quality,
            "momentum_rs": momentum_rs,
            "catalyst_sentiment": catalyst_sentiment,
            "risk_discipline": risk_discipline,
        }

        if sec.get("available"):
            overall = (
                0.32 * fundamental_quality
                + 0.30 * momentum_rs
                + 0.18 * catalyst_sentiment
                + 0.20 * risk_discipline
            )
        else:
            overall = (
                0.15 * fundamental_quality
                + 0.42 * momentum_rs
                + 0.20 * catalyst_sentiment
                + 0.23 * risk_discipline
            )
        overall_score = round(_clamp(overall, 0.0, 100.0), 1)

        if overall_score >= 74.0:
            rating = "STRONG_BUY"
        elif overall_score >= 60.0:
            rating = "ACCUMULATE"
        elif overall_score >= 44.0:
            rating = "NEUTRAL"
        elif overall_score >= 32.0:
            rating = "REDUCE"
        else:
            rating = "AVOID"

        return pillars, overall_score, rating

    @staticmethod
    def _build_theses_and_trade_plan(
        market_data: dict[str, Any],
        quant: dict[str, Any],
        technicals: dict[str, Any],
        sec: dict[str, Any],
        news: dict[str, Any],
        pillars: dict[str, float],
        overall_score: float,
        rating: str,
        eur_usd_rate: float,
        nav_eur: float,
    ) -> tuple[list[str], list[str], dict[str, Any], str]:
        sym = market_data["symbol"]
        price = float(market_data["current_price"])
        ccy = sec.get("reporting_currency") or "USD"
        m = sec.get("metrics") or {}
        mtf = technicals.get("mtf_matrix") or {}

        bull_case: list[str] = []
        bear_case: list[str] = []

        # Fundamental bull/bear points
        if sec.get("available"):
            rev = m.get("revenue")
            rev_g = m.get("revenue_yoy_growth_pct")
            op_m = m.get("operating_margin_pct")
            net_m = m.get("net_profit_margin_pct")
            if rev is not None and (rev_g is None or rev_g >= 5.0):
                g_str = f" ({rev_g:+.1f}% YoY)" if rev_g is not None else ""
                bull_case.append(
                    f"Audited SEC XBRL scale: {_fmt_money_compact(rev, ccy)} revenue{g_str} with "
                    f"{_fmt_pct(op_m, signed=False)} operating margin and {_fmt_pct(net_m, signed=False)} net margin."
                )
            elif rev is not None:
                bear_case.append(
                    f"Top-line deceleration in SEC filings: revenue {_fmt_money_compact(rev, ccy)} "
                    f"({rev_g:+.1f}% YoY) pressures multiple expansion."
                )

            net_cash = m.get("net_cash")
            cash_v = m.get("cash_and_equivalents")
            debt_v = m.get("total_debt")
            if net_cash is not None and net_cash > 0:
                bull_case.append(
                    f"Fortress balance sheet: {_fmt_money_compact(cash_v, ccy)} cash vs "
                    f"{_fmt_money_compact(debt_v, ccy)} debt (net cash {_fmt_money_compact(net_cash, ccy)})."
                )
            elif debt_v is not None and cash_v is not None and debt_v > cash_v:
                bear_case.append(
                    f"Net leverage exposure: {_fmt_money_compact(debt_v, ccy)} total debt exceeds "
                    f"{_fmt_money_compact(cash_v, ccy)} cash on hand."
                )

            pe = m.get("trailing_pe")
            if pe is not None:
                if pe <= 30.0:
                    bull_case.append(f"Reasonable trailing earnings valuation at {pe:.1f}x P/E relative to quality.")
                elif pe >= 45.0:
                    bear_case.append(f"Elevated valuation sensitivity at {pe:.1f}x trailing P/E leaves slim margin for earnings misses.")

        # Momentum & Relative Strength points
        a1y = quant.get("alpha_vs_spy_1y")
        a3m = quant.get("alpha_vs_spy_3m")
        if a1y is not None and a1y > 3.0:
            bull_case.append(
                f"Persistent institutional leadership: {a1y:+.1f}% 1Y alpha vs SPY "
                f"(1Y return {_fmt_pct(quant.get('ret_1y'))}, Sharpe {quant['sharpe_1y']:.2f})."
            )
        elif a3m is not None and a3m < -3.0:
            bear_case.append(
                f"Relative strength lag vs S&P 500: {a3m:+.1f}% 3M alpha vs SPY "
                f"(3M return {_fmt_pct(quant.get('ret_3m'))})."
            )

        if technicals.get("golden_cross") is True and (technicals.get("price_vs_sma_200_pct") or 0) > 0:
            bull_case.append(
                f"Constructive secular trend structure: price holds {technicals['price_vs_sma_200_pct']:+.1f}% above "
                f"200d SMA (${technicals['sma_200']:,.2f}) with 50d/200d Golden Cross intact."
            )
        elif technicals.get("price_vs_sma_50_pct") is not None and technicals["price_vs_sma_50_pct"] < -2.0:
            bear_case.append(
                f"Overhead technical supply: trading {technicals['price_vs_sma_50_pct']:+.1f}% below 50d SMA "
                f"(${technicals['sma_50']:,.2f}); key resistance at ${technicals['resistance_20d']:,.2f}."
            )

        # Volatility & Drawdown risks
        vol = float(quant.get("annualized_vol_pct") or 0.0)
        dd = float(quant.get("max_drawdown_1y_pct") or 0.0)
        beta = quant.get("beta_vs_spy")
        if dd >= 18.0 or vol >= 35.0:
            beta_str = f", Beta {beta:.2f}x SPY" if beta is not None else ""
            bear_case.append(
                f"High tail-risk profile: {vol:.1f}% annualized volatility, {dd:.1f}% 1Y max drawdown{beta_str}."
            )
        else:
            bull_case.append(
                f"Disciplined volatility profile: {vol:.1f}% annualized vol and {dd:.1f}% 1Y max drawdown "
                f"support cleaner risk-adjusted compounding."
            )

        # News catalyst points
        if news.get("bullish_catalysts"):
            top_b = news["bullish_catalysts"][0]
            bull_case.append(f"Positive wire catalyst ({top_b['sentiment_score']:+.2f}): \"{top_b['title']}\".")
        if news.get("bearish_risks"):
            top_r = news["bearish_risks"][0]
            bear_case.append(f"Active headline risk ({top_r['sentiment_score']:+.2f}): \"{top_r['title']}\".")

        # Guarantee 3-4 concrete points on each side
        if len(bull_case) < 3:
            bull_case.append(
                f"Deep liquidity with {_fmt_money_compact(quant['avg_dollar_vol_20d'], 'USD')}/day 20d avg dollar volume "
                f"and key support anchored near ${technicals['support_20d']:,.2f}."
            )
        if len(bull_case) < 3:
            bull_case.append(
                f"52-week range positioning at {quant['range_52w_pct']:.1f}% (${quant['low_52w']:,.2f}–${quant['high_52w']:,.2f}) "
                f"offers defined upside toward ${technicals['resistance_60d']:,.2f}."
            )
        if len(bear_case) < 3:
            bear_case.append(
                f"Macro & factor beta exposure (Beta {_fmt_num(beta, 2, 'x')}) leaves {sym} vulnerable to broad equity de-risking."
            )
        if len(bear_case) < 3:
            bear_case.append(
                f"Daily ATR of ${quant['atr_14_daily']:,.2f} ({quant['atr_14_pct']:.2f}%) requires strict stop discipline below ${technicals['support_20d']:,.2f}."
            )

        bull_case = bull_case[:4]
        bear_case = bear_case[:4]

        # Actionable €5,000 Trade Plan respecting 1% ATR risk discipline
        atr_d = max(float(quant.get("atr_14_daily") or price * 0.02), price * 0.008)
        dec = 4 if price < 10 else 2

        if rating in ("STRONG_BUY", "ACCUMULATE"):
            bias = "LONG"
            entry_high = round(price * 1.004, dec)
            entry_low = round(max(price - 0.65 * atr_d, technicals["support_20d"] * 0.995), dec)
            if entry_low >= entry_high:
                entry_low = round(price * 0.985, dec)
            entry_mid = (entry_low + entry_high) / 2.0
            stop_atr = entry_mid - 1.85 * atr_d
            invalidation_stop = round(max(price * 0.80, min(stop_atr, entry_low * 0.985)), dec)
            risk_per_share = max(entry_mid - invalidation_stop, price * 0.015)
            target_1 = round(entry_mid + 2.0 * risk_per_share, dec)
            target_2 = round(max(entry_mid + 3.5 * risk_per_share, technicals["resistance_60d"]), dec)
            rr_ratio = round((target_1 - entry_mid) / risk_per_share, 2)
            conviction_scale = 1.0 if rating == "STRONG_BUY" else 0.78
        elif rating == "NEUTRAL":
            bias = "NEUTRAL_WAIT"
            entry_low = round(max(technicals["support_20d"], price - 1.1 * atr_d), dec)
            entry_high = round(price * 0.998, dec)
            if entry_low >= entry_high:
                entry_low = round(price * 0.975, dec)
            entry_mid = (entry_low + entry_high) / 2.0
            invalidation_stop = round(entry_low - 1.5 * atr_d, dec)
            risk_per_share = max(entry_mid - invalidation_stop, price * 0.015)
            target_1 = round(entry_mid + 2.0 * risk_per_share, dec)
            target_2 = round(entry_mid + 3.2 * risk_per_share, dec)
            rr_ratio = round((target_1 - entry_mid) / risk_per_share, 2)
            conviction_scale = 0.45
        else:
            bias = "SHORT_OR_AVOID"
            entry_low = round(price * 0.996, dec)
            entry_high = round(min(price + 0.65 * atr_d, technicals["resistance_20d"] * 1.005), dec)
            if entry_high <= entry_low:
                entry_high = round(price * 1.015, dec)
            entry_mid = (entry_low + entry_high) / 2.0
            invalidation_stop = round(entry_high + 1.8 * atr_d, dec)
            risk_per_share = max(invalidation_stop - entry_mid, price * 0.015)
            target_1 = round(max(0.01, entry_mid - 2.0 * risk_per_share), dec)
            target_2 = round(max(0.01, entry_mid - 3.2 * risk_per_share), dec)
            rr_ratio = round((entry_mid - target_1) / risk_per_share, 2)
            conviction_scale = 0.25 if rating == "REDUCE" else 0.0

        # Exact 1% NAV ATR risk sizing in EUR
        risk_budget_eur = float(nav_eur) * 0.01  # 1.0% risk budget (e.g. €50 on €5,000)
        stop_dist_pct = abs(entry_mid - invalidation_stop) / max(entry_mid, 1e-6)
        raw_alloc_eur = (risk_budget_eur / max(stop_dist_pct, 0.012)) * conviction_scale
        max_pos_eur = float(nav_eur) * 0.24  # Respect 24% max single-position cap
        suggested_eur_allocation = round(min(raw_alloc_eur, max_pos_eur), 2) if conviction_scale > 0 else 0.0
        implied_risk_eur = round(suggested_eur_allocation * stop_dist_pct, 2)
        fx = max(0.5, float(eur_usd_rate))
        suggested_shares = round((suggested_eur_allocation * fx) / price, 4) if price > 0 else 0.0

        trade_plan = {
            "bias": bias,
            "entry_zone_low": entry_low,
            "entry_zone_high": entry_high,
            "invalidation_stop": invalidation_stop,
            "stop_distance_pct": round(stop_dist_pct * 100.0, 2),
            "target_1": target_1,
            "target_2": target_2,
            "risk_reward_ratio": rr_ratio,
            "nav_eur_basis": round(float(nav_eur), 2),
            "risk_budget_eur": round(risk_budget_eur, 2),
            "implied_risk_eur": implied_risk_eur,
            "suggested_eur_allocation": suggested_eur_allocation,
            "suggested_shares": suggested_shares,
        }

        # Executive Summary
        mtf_summary = "/".join(
            f"{tf}:{mtf[tf]['trend'][0]}" for tf in ("15m", "1h", "1d") if tf in mtf
        )
        sec_snippet = ""
        if sec.get("available") and m.get("revenue") is not None:
            yoy_val = m.get("revenue_yoy_growth_pct")
            nm_val = m.get("net_profit_margin_pct")
            yoy_part = f" ({yoy_val:+.1f}% YoY)" if yoy_val is not None else ""
            nm_part = f" and {nm_val:.1f}% net margin" if nm_val is not None else ""
            sec_snippet = (
                f" SEC EDGAR audited {m.get('revenue_period') or 'financials'} show "
                f"{_fmt_money_compact(m['revenue'], ccy)} revenue{yoy_part}{nm_part}."
            )
        else:
            sec_snippet = f" Classified as {sec.get('asset_classification', 'ETF/Asset')} (non-corporate XBRL)."

        executive_summary = (
            f"{market_data['company_name']} ({sym}) earns a {rating} rating ({overall_score:.1f}/100) "
            f"trading at ${price:,.2f} ({market_data['change_1d_pct']:+.2f}% 1D, 1Y return {_fmt_pct(quant.get('ret_1y'))}, "
            f"1Y alpha vs SPY {_fmt_pct(quant.get('alpha_vs_spy_1y'))}, MTF [{mtf_summary}])."
            f"{sec_snippet} "
            f"For a €{nav_eur:,.0f} desk portfolio under strict 1% ATR risk (€{risk_budget_eur:,.0f} max risk), "
            f"suggested allocation is €{suggested_eur_allocation:,.2f} ({bias}) with invalidation at ${invalidation_stop:,.2f} "
            f"and initial target ${target_1:,.2f} ({rr_ratio:.2f}R)."
        )

        return bull_case, bear_case, trade_plan, executive_summary

    async def _optional_llm_synthesis(
        self,
        llm_strategist: LLMStrategist | None,
        dossier_summary: dict[str, Any],
    ) -> dict[str, Any]:
        if llm_strategist is None or not llm_strategist.is_active:
            return {"active": False, "provider": None, "synthesis": None}

        provider, credential = llm_strategist._detect_provider()
        if not provider:
            return {"active": False, "provider": None, "synthesis": None}

        prompt = (
            "You are a Goldman Sachs / Morgan Stanley senior equity research strategist. "
            "Given the live SEC EDGAR, quantitative, and news metrics below, return STRICT JSON ONLY: "
            '{"thesis": "<=45 word institutional conviction summary", "key_catalyst": "<=20 words", "key_risk": "<=20 words"}.\n\n'
            f"Ticker: {dossier_summary['symbol']} ({dossier_summary['company_name']}) | Price: ${dossier_summary['price']}\n"
            f"Rating: {dossier_summary['rating']} ({dossier_summary['overall_score']}/100) | Pillars: {dossier_summary['pillars']}\n"
            f"Quant: 1M={dossier_summary['ret_1m']}%, 1Y={dossier_summary['ret_1y']}%, Alpha1Y={dossier_summary['alpha_1y']}%, "
            f"Vol={dossier_summary['vol']}%, DD={dossier_summary['dd']}%, Beta={dossier_summary['beta']}\n"
            f"SEC Fundamentals: {dossier_summary['sec_brief']}\n"
            f"News Sentiment: {dossier_summary['news_sent']:+.2f} | Headlines: {dossier_summary['headlines']}\n"
        )

        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                if provider == "Gemini":
                    raw = await llm_strategist._call_gemini(client, credential, prompt)
                elif provider == "OpenAI":
                    raw = await llm_strategist._call_openai(client, credential, prompt)
                else:
                    raw = await llm_strategist._call_ollama(client, credential, prompt)
            parsed = _extract_json_object(raw)
            if parsed and parsed.get("thesis"):
                return {
                    "active": True,
                    "provider": provider,
                    "synthesis": str(parsed.get("thesis")).strip(),
                    "key_catalyst": str(parsed.get("key_catalyst") or "").strip() or None,
                    "key_risk": str(parsed.get("key_risk") or "").strip() or None,
                }
        except Exception as exc:
            logger.warning("LLM research memo synthesis failed (%s); falling back cleanly.", exc)

        return {"active": False, "provider": provider, "synthesis": None}

    # ------------------------------------------------------------------
    # Public Main Analysis Entrypoint
    # ------------------------------------------------------------------

    async def analyze(
        self,
        symbol: str,
        signal: CompositeSignal | None = None,
        news_engine: NewsSentimentEngine | None = None,
        memory_graph: TemporalMemoryGraph | None = None,
        llm_strategist: LLMStrategist | None = None,
        eur_usd_rate: float = 1.08,
        nav_eur: float = 5000.0,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Run full 5-layer institutional deep research analysis for any ticker."""
        sym = _normalize_symbol(symbol)
        now = time.time()

        if not force_refresh and sym in self._dossier_cache:
            cached_ts, cached_dossier = self._dossier_cache[sym]
            if (now - cached_ts) < self.DOSSIER_TTL_S:
                return copy.deepcopy(cached_dossier)

        # Step 1 & 3 initial fetches concurrently (Yahoo 1d/1h/15m + SPY 1y + Yahoo RSS)
        tasks = [
            self._fetch_yahoo_chart(sym, "1d", "1y"),
            self._fetch_yahoo_chart(sym, "1h", "1mo"),
            self._fetch_yahoo_chart(sym, "15m", "5d"),
            self._get_spy_1y(force_refresh=force_refresh) if sym != "SPY" else asyncio.sleep(0, result=None),
            self._fetch_ticker_news(sym, news_engine),
        ]
        chart_1d, chart_1h, chart_15m, spy_1d, news_bundle = await asyncio.gather(*tasks)

        if chart_1d is None or chart_1d["closes"].size < 2:
            raise ValueError(f"Unable to fetch Yahoo Finance market data for ticker '{sym}'.")

        if sym == "SPY":
            spy_1d = chart_1d
            self._spy_1y_cache = (time.time(), chart_1d)

        market_data, quant_metrics, technicals, _ = self._build_market_and_quant(
            sym, chart_1d, chart_1h, chart_15m, spy_1d
        )

        # Step 2: Official U.S. SEC EDGAR filings & XBRL fundamentals
        sec_data = await self._fetch_sec_fundamentals(
            symbol=sym,
            current_price=float(market_data["current_price"]),
            price_currency=str(market_data["currency"]),
            instrument_type=str(market_data["instrument_type"]),
            eur_usd_rate=float(eur_usd_rate),
        )
        # Prefer SEC official company name if Yahoo returned only ticker symbol
        if sec_data.get("company_name") and market_data["company_name"].upper() == sym:
            market_data["company_name"] = sec_data["company_name"]

        # Step 4: Knowledge Graph Memory & Live 7-Agent Consensus
        regime_hint = signal.regime if signal is not None else (
            "TRENDING_UP" if (technicals.get("price_vs_sma_50_pct") or 0) > 1.5 else (
                "TRENDING_DOWN" if (technicals.get("price_vs_sma_50_pct") or 0) < -1.5 else "MEAN_REVERTING"
            )
        )
        side_hint = "LONG" if (signal is None or signal.composite_score >= 0) else "SHORT"

        if memory_graph is not None:
            try:
                kg_ctx = memory_graph.retrieve_context(
                    symbol=sym,
                    regime=regime_hint,
                    side=side_hint,
                    fear_greed_value=50,
                )
                graph_memory = {"available": True, **kg_ctx}
            except Exception as exc:
                logger.warning("Knowledge graph retrieval failed for %s: %s", sym, exc)
                graph_memory = {
                    "available": False,
                    "lesson": None,
                    "regime_memory": None,
                    "similar_episodes": [],
                    "linked_news": [],
                    "prompt_context": "",
                }
        else:
            graph_memory = {
                "available": False,
                "lesson": None,
                "regime_memory": None,
                "similar_episodes": [],
                "linked_news": [],
                "prompt_context": "",
            }

        live_signal_summary: dict[str, Any] | None = None
        if signal is not None:
            live_signal_summary = {
                "symbol": signal.symbol,
                "action": signal.action,
                "composite_score": round(float(signal.composite_score), 2),
                "confidence": round(float(signal.confidence), 3),
                "regime": signal.regime,
                "htf_bias": round(float(signal.htf_bias), 3),
                "expected_edge_bps": round(float(signal.expected_edge_bps), 2),
                "ai_verdict": signal.ai_verdict,
                "ai_thesis": signal.ai_thesis,
                "rsi_14": round(float(signal.rsi_14), 2),
                "adx_14": round(float(signal.adx_14), 2),
                "rationale": signal.rationale,
                "agents": [
                    {
                        "agent_name": a.agent_name,
                        "display_name": a.display_name,
                        "score": round(float(a.score), 3),
                        "weight": round(float(a.weight), 3),
                        "weighted_contribution": round(float(a.weighted_contribution), 2),
                        "rationale": a.rationale,
                    }
                    for a in signal.agents
                ],
            }

        # Step 5: 4-Pillar Composite Rating, Bull/Bear Case & Trade Plan
        pillars, overall_score, rating = self._compute_pillar_scores(
            market_data=market_data,
            quant=quant_metrics,
            technicals=technicals,
            sec=sec_data,
            news=news_bundle,
            signal=signal,
        )

        bull_case, bear_case, trade_plan, executive_summary = self._build_theses_and_trade_plan(
            market_data=market_data,
            quant=quant_metrics,
            technicals=technicals,
            sec=sec_data,
            news=news_bundle,
            pillars=pillars,
            overall_score=overall_score,
            rating=rating,
            eur_usd_rate=eur_usd_rate,
            nav_eur=nav_eur,
        )

        # Strip internal _raw_items from news_bundle before building final dossier
        news_clean = {k: v for k, v in news_bundle.items() if k != "_raw_items"}

        sec_m = sec_data.get("metrics") or {}
        llm_memo = await self._optional_llm_synthesis(
            llm_strategist,
            {
                "symbol": sym,
                "company_name": market_data["company_name"],
                "price": market_data["current_price"],
                "rating": rating,
                "overall_score": overall_score,
                "pillars": pillars,
                "ret_1m": quant_metrics["ret_1m"],
                "ret_1y": quant_metrics["ret_1y"],
                "alpha_1y": quant_metrics["alpha_vs_spy_1y"],
                "vol": quant_metrics["annualized_vol_pct"],
                "dd": quant_metrics["max_drawdown_1y_pct"],
                "beta": quant_metrics["beta_vs_spy"],
                "sec_brief": (
                    f"Rev={_fmt_money_compact(sec_m.get('revenue'), sec_data.get('reporting_currency', 'USD'))} "
                    f"YoY={sec_m.get('revenue_yoy_growth_pct')}%, NetMargin={sec_m.get('net_profit_margin_pct')}%, "
                    f"P/E={sec_m.get('trailing_pe')}"
                    if sec_data.get("available")
                    else sec_data.get("asset_classification")
                ),
                "news_sent": news_clean["news_sentiment_score"],
                "headlines": [h["title"] for h in news_clean["recent_headlines"][:4]],
            },
        )

        generated_at = time.time()
        dossier: dict[str, Any] = {
            "symbol": sym,
            "company_name": market_data["company_name"],
            "generated_at": generated_at,
            "generated_at_utc": datetime.fromtimestamp(generated_at, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            ),
            "in_universe": sym in SYMBOL_MAP,
            "rating": rating,
            "overall_score": overall_score,
            "pillars": pillars,
            "executive_summary": executive_summary,
            "market_data": market_data,
            "quant_metrics": quant_metrics,
            "technicals": technicals,
            "mtf_matrix": technicals["mtf_matrix"],
            "sec_fundamentals": sec_data,
            "news": news_clean,
            "graph_memory": graph_memory,
            "live_signal": live_signal_summary,
            "bull_case": bull_case,
            "bear_case": bear_case,
            "trade_plan": trade_plan,
            "llm_memo": llm_memo,
        }

        self._dossier_cache[sym] = (generated_at, copy.deepcopy(dossier))
        return dossier

    # ------------------------------------------------------------------
    # Institutional Markdown Equity Research Dossier Renderer
    # ------------------------------------------------------------------

    def to_markdown_dossier(self, dossier: dict[str, Any]) -> str:
        """Render an institutional Goldman/Morgan-Stanley-caliber Markdown equity research report."""
        sym = dossier["symbol"]
        company = dossier["company_name"]
        md = dossier["market_data"]
        q = dossier["quant_metrics"]
        t = dossier["technicals"]
        mtf = dossier["mtf_matrix"]
        sec = dossier["sec_fundamentals"]
        sec_m = sec.get("metrics") or {}
        ccy = sec.get("reporting_currency") or "USD"
        news = dossier["news"]
        pillars = dossier["pillars"]
        plan = dossier["trade_plan"]
        rating = dossier["rating"]
        overall = dossier["overall_score"]

        lines: list[str] = [
            f"# INSTITUTIONAL EQUITY RESEARCH DOSSIER: {company} (`{sym}`)",
            "",
            f"> **Meridian Global Research · Quantitative & Fundamental Desk** | "
            f"Generated `{dossier['generated_at_utc']}` | "
            f"Exchange: `{md['exchange_name']}` | State: `{md['market_state']}`",
            "",
            f"## Rating: **`{rating}`** · Composite Score: **`{overall:.1f} / 100`**",
            "",
            f"{dossier['executive_summary']}",
            "",
            "---",
            "",
            "## 1. 4-Pillar Institutional Research Scorecard",
            "",
            "| Research Pillar | Score (0–100) | Assessment |",
            "| :--- | ---: | :--- |",
        ]

        def _tier(sc: float) -> str:
            if sc >= 75:
                return "Institutional Leader"
            if sc >= 60:
                return "Constructive"
            if sc >= 45:
                return "Neutral / Balanced"
            return "Cautious / Weak"

        pillar_labels = [
            ("Fundamental Quality (SEC XBRL)", pillars["fundamental_quality"]),
            ("Momentum & Relative Strength vs SPY", pillars["momentum_rs"]),
            ("Catalyst & Live News NLP Sentiment", pillars["catalyst_sentiment"]),
            ("Risk Discipline & Valuation Sanity", pillars["risk_discipline"]),
        ]
        for lbl, sc in pillar_labels:
            lines.append(f"| **{lbl}** | **{sc:.1f}** | {_tier(sc)} |")

        lines.extend(
            [
                "",
                "---",
                "",
                "## 2. Market Performance, Relative Strength & Quantitative Risk",
                "",
                "| Metric | Value | Benchmark / Context |",
                "| :--- | ---: | :--- |",
                f"| **Last Price / 1D Change** | `${md['current_price']:,.2f}` (`{md['change_1d_pct']:+.2f}%`) | Prev Close `${md['prev_close']:,.2f}` |",
                f"| **5D / 1M / 3M Returns** | `{_fmt_pct(q['ret_5d'])}` / `{_fmt_pct(q['ret_1m'])}` / `{_fmt_pct(q['ret_3m'])}` | SPY 1M `{_fmt_pct(q.get('spy_ret_1m'))}` · 3M `{_fmt_pct(q.get('spy_ret_3m'))}` |",
                f"| **6M / 1Y Returns** | `{_fmt_pct(q['ret_6m'])}` / `{_fmt_pct(q['ret_1y'])}` | SPY 1Y `{_fmt_pct(q.get('spy_ret_1y'))}` |",
                f"| **Alpha vs S&P 500 (1M / 3M / 1Y)** | `{_fmt_pct(q['alpha_vs_spy_1m'])}` / `{_fmt_pct(q['alpha_vs_spy_3m'])}` / `{_fmt_pct(q['alpha_vs_spy_1y'])}` | Excess Return vs `SPY` |",
                f"| **OLS Beta vs SPY** | `{_fmt_num(q['beta_vs_spy'], 2, 'x')}` | 1Y daily covariance slope |",
                f"| **Annualized Volatility / 1Y Sharpe** | `{q['annualized_vol_pct']:.2f}%` / `{q['sharpe_1y']:.2f}` | Rf = 4.25% annualized |",
                f"| **1Y Max Drawdown** | `-{q['max_drawdown_1y_pct']:.2f}%` | Peak-to-trough daily close |",
                f"| **52-Week Range Positioning** | `{q['range_52w_pct']:.1f}%` | Low `${q['low_52w']:,.2f}` — High `${q['high_52w']:,.2f}` |",
                f"| **20D Avg Dollar Volume / Vol Surge** | `{_fmt_money_compact(q['avg_dollar_vol_20d'], 'USD')}` / `{q['volume_surge_ratio']:.2f}x` | Daily ATR(14) `${q['atr_14_daily']:,.2f}` (`{q['atr_14_pct']:.2f}%`) |",
                "",
                "### Multi-Timeframe Technical Matrix & Pivots",
                "",
                "| Timeframe | Trend | RSI(14) | Dist vs EMA-21 | Above EMA-55 |",
                "| :--- | :---: | ---: | ---: | :---: |",
            ]
        )

        for tf in ("15m", "1h", "1d"):
            row = mtf.get(tf) or {}
            above_str = "YES" if row.get("above_ema_55") is True else ("NO" if row.get("above_ema_55") is False else "N/A")
            lines.append(
                f"| `{tf}` | **{row.get('trend', 'NEUTRAL')}** | `{_fmt_num(row.get('rsi'), 1)}` | "
                f"`{_fmt_pct(row.get('ema_21_dist_pct'))}` | {above_str} |"
            )

        lines.extend(
            [
                "",
                f"- **Moving Averages:** 50d SMA `{_fmt_money_compact(t['sma_50'], 'USD') if t['sma_50'] and t['sma_50'] > 9999 else ('$' + format(t['sma_50'], ',.2f') if t['sma_50'] else 'N/A')}` "
                f"(`{_fmt_pct(t['price_vs_sma_50_pct'])}`) | 200d SMA `{'$' + format(t['sma_200'], ',.2f') if t['sma_200'] else 'N/A'}` "
                f"(`{_fmt_pct(t['price_vs_sma_200_pct'])}`) | Cross: `{'GOLDEN CROSS' if t['golden_cross'] is True else ('DEATH CROSS' if t['golden_cross'] is False else 'N/A')}`",
                f"- **Key Support Pivots:** 20D Low `${t['support_20d']:,.2f}` · 60D Low `${t['support_60d']:,.2f}`",
                f"- **Key Resistance Pivots:** 20D High `${t['resistance_20d']:,.2f}` · 60D High `${t['resistance_60d']:,.2f}`",
                "",
                "---",
                "",
                "## 3. Official U.S. SEC EDGAR Audited Fundamentals & Filings",
                "",
            ]
        )

        if sec.get("available"):
            lines.extend(
                [
                    f"- **SEC Entity:** {sec['company_name']} | **CIK:** `{sec['cik']}` | "
                    f"**SIC:** `{sec.get('sic') or 'N/A'}` ({sec.get('sic_description') or 'N/A'}) | "
                    f"**FY End:** `{sec.get('fiscal_year_end') or 'N/A'}` | **Reporting Currency:** `{ccy}`",
                    "",
                    "| Audited Financial Metric | Value | Period / Notes |",
                    "| :--- | ---: | :--- |",
                    f"| **Revenue ({sec_m.get('revenue_period') or 'Latest'})** | `{_fmt_money_compact(sec_m.get('revenue'), ccy)}` | YoY Growth `{_fmt_pct(sec_m.get('revenue_yoy_growth_pct'))}` (as of `{sec_m.get('revenue_end_date') or 'N/A'}`) |",
                    f"| **Operating Income / Margin** | `{_fmt_money_compact(sec_m.get('operating_income'), ccy)}` | Operating Margin `{_fmt_pct(sec_m.get('operating_margin_pct'), signed=False)}` |",
                    f"| **Net Income / Margin** | `{_fmt_money_compact(sec_m.get('net_income'), ccy)}` | Net Margin `{_fmt_pct(sec_m.get('net_profit_margin_pct'), signed=False)}` |",
                    f"| **Diluted EPS** | `{_fmt_num(sec_m.get('diluted_eps'), 2)} {ccy}` | Diluted per-share earnings |",
                    f"| **Cash & Equivalents** | `{_fmt_money_compact(sec_m.get('cash_and_equivalents'), ccy)}` | As of `{sec_m.get('cash_end_date') or 'N/A'}` |",
                    f"| **Total Debt / Net Cash** | `{_fmt_money_compact(sec_m.get('total_debt'), ccy)}` / `{_fmt_money_compact(sec_m.get('net_cash'), ccy)}` | Cash/Debt `{_fmt_num(sec_m.get('cash_to_debt_ratio'), 2, 'x')}` |",
                    f"| **Implied Market Cap (USD)** | `{_fmt_money_compact(sec_m.get('market_cap_usd'), 'USD')}` | Shares `{_fmt_num(sec_m.get('shares_outstanding'), 0)}` |",
                    f"| **Trailing P/E / Price-to-Sales** | `{_fmt_num(sec_m.get('trailing_pe'), 2, 'x')}` / `{_fmt_num(sec_m.get('price_to_sales'), 2, 'x')}` | Market Cap vs Audited XBRL |",
                    "",
                ]
            )
            if sec.get("filings"):
                lines.extend(
                    [
                        "### Recent Official SEC EDGAR Filings",
                        "",
                        "| Form | Filing Date | Report Date | Document |",
                        "| :---: | :---: | :---: | :--- |",
                    ]
                )
                for f in sec["filings"]:
                    lines.append(
                        f"| **`{f['form']}`** | `{f['filing_date']}` | `{f['report_date'] or '—'}` | [{f['description']}]({f['url']}) |"
                    )
                lines.append("")
        else:
            lines.extend(
                [
                    f"_{sec.get('note') or 'SEC EDGAR XBRL fundamentals unavailable for this instrument.'}_",
                    "",
                ]
            )

        lines.extend(
            [
                "---",
                "",
                "## 4. Bull Case vs. Bear Case Investment Thesis",
                "",
                "### Bull Case",
            ]
        )
        for pt in dossier["bull_case"]:
            lines.append(f"- {pt}")

        lines.extend(["", "### Bear Case & Key Risks"])
        for pt in dossier["bear_case"]:
            lines.append(f"- {pt}")

        lines.extend(
            [
                "",
                "---",
                "",
                f"## 5. Actionable €{plan['nav_eur_basis']:,.0f} Portfolio Trade Plan (1% ATR Risk Discipline)",
                "",
                "| Parameter | Value |",
                "| :--- | ---: |",
                f"| **Directional Bias** | **`{plan['bias']}`** |",
                f"| **Entry Zone** | `${plan['entry_zone_low']:,.2f}` – `${plan['entry_zone_high']:,.2f}` |",
                f"| **Invalidation Stop** | `${plan['invalidation_stop']:,.2f}` (`{plan['stop_distance_pct']:.2f}%` risk) |",
                f"| **Target 1 / Target 2** | `${plan['target_1']:,.2f}` / `${plan['target_2']:,.2f}` |",
                f"| **Risk / Reward Ratio (to T1)** | `{plan['risk_reward_ratio']:.2f}R` |",
                f"| **Suggested EUR Allocation** | **`€{plan['suggested_eur_allocation']:,.2f}`** (~`{plan['suggested_shares']:.3f}` units) |",
                f"| **Implied Max Risk (1% Cap)** | `€{plan['implied_risk_eur']:,.2f}` (budget `€{plan['risk_budget_eur']:,.2f}`) |",
                "",
                "---",
                "",
                "## 6. Live News NLP Sentiment & Catalyst Wire",
                "",
                f"- **Aggregate NLP Sentiment:** `{news['news_sentiment_score']:+.3f}` across `{news['article_count']}` headlines",
                "",
            ]
        )
        if news.get("recent_headlines"):
            lines.extend(
                [
                    "| Sentiment | Impact | Category | Headline |",
                    "| ---: | :---: | :--- | :--- |",
                ]
            )
            for h in news["recent_headlines"][:8]:
                title_esc = h["title"].replace("|", "\\|")
                link = f"[{title_esc}]({h['url']})" if h.get("url") else title_esc
                lines.append(
                    f"| `{h['sentiment_score']:+.2f}` | `{h['impact']}` | `{h['category']}` | {link} |"
                )
            lines.append("")

        llm = dossier.get("llm_memo") or {}
        if llm.get("active") and llm.get("synthesis"):
            lines.extend(
                [
                    "---",
                    "",
                    f"## 7. AI Strategist Qualitative Overlay ({llm.get('provider')})",
                    "",
                    f"> {llm['synthesis']}",
                    "",
                ]
            )

        return "\n".join(lines)
