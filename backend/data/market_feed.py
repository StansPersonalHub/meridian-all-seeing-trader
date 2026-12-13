"""Live Market Data Feed for Meridian Quantitative Trading Desk.

Connects to:
- Coinbase Exchange Public REST API (primary crypto candles, L2 orderbooks, 24h stats)
- Kraken Public REST API (batched cross-venue crypto price verification + OHLC fallback)
- Yahoo Finance v8 Chart API (US equity quotes, intraday candles, and fallback)
"""

from __future__ import annotations

import asyncio
import logging
import statistics
import time
from collections import deque
from typing import Any

import httpx

from backend.config import (
    CRYPTO_SYMBOLS,
    EQUITY_SYMBOLS,
    EUR_FX_URL,
    FEAR_GREED_URL,
    SYMBOL_MAP,
    UNIVERSE,
    SymbolSpec,
)
from backend.models import Candle, MacroContext, MarketTick, OrderBook, OrderBookLevel, Timeframe

logger = logging.getLogger(__name__)

COINBASE_BASE_URL = "https://api.exchange.coinbase.com"
KRAKEN_BASE_URL = "https://api.kraken.com/0/public"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart"

COINBASE_GRANULARITY: dict[Timeframe, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
}

KRAKEN_INTERVAL: dict[Timeframe, int] = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "1h": 60,
}

YAHOO_TIMEFRAME_MAP: dict[Timeframe, tuple[str, str]] = {
    "1m": ("1m", "1d"),
    "5m": ("5m", "5d"),
    "15m": ("15m", "5d"),
    "1h": ("1h", "1mo"),
}

# Kraken returns canonical ISO-prefixed keys (e.g. XXBTZUSD) for legacy pairs.
KRAKEN_CANONICAL_TO_SYMBOL: dict[str, str] = {
    "XXBTZUSD": "BTC-USD",
    "XBTUSD": "BTC-USD",
    "XETHZUSD": "ETH-USD",
    "ETHUSD": "ETH-USD",
    "SOLUSD": "SOL-USD",
    "XXRPZUSD": "XRP-USD",
    "XRPUSD": "XRP-USD",
    "LINKUSD": "LINK-USD",
    "AVAXUSD": "AVAX-USD",
}


def _compute_ema_latest(values: list[float], period: int = 21) -> float | None:
    """Compute the latest causal Exponential Moving Average seeded with initial SMA."""
    if not values or period <= 0:
        return None
    alpha = 2.0 / (period + 1.0)
    one_minus_alpha = 1.0 - alpha
    if len(values) >= period:
        ema_val = sum(values[:period]) / period
        for val in values[period:]:
            ema_val = alpha * val + one_minus_alpha * ema_val
        return ema_val
    # Graceful fallback when fewer than `period` bars are available
    ema_val = values[0]
    for val in values[1:]:
        ema_val = alpha * val + one_minus_alpha * ema_val
    return ema_val



def _compute_book_metrics(
    bids: list[OrderBookLevel],
    asks: list[OrderBookLevel],
) -> tuple[float, float, float, float, float]:
    """Compute best_bid, best_ask, mid_price, spread_bps, and top-10 weighted imbalance."""
    if not bids or not asks:
        best_bid = bids[0].price if bids else 0.0
        best_ask = asks[0].price if asks else 0.0
        mid = best_bid or best_ask
        return best_bid, best_ask, mid, 0.0, 0.0

    best_bid = bids[0].price
    best_ask = asks[0].price
    mid_price = (best_bid + best_ask) / 2.0
    spread_bps = ((best_ask - best_bid) / mid_price) * 10000.0 if mid_price > 0 else 0.0

    bid_weighted = 0.0
    for i, level in enumerate(bids[:10]):
        weight = 1.0 / (1.0 + 0.3 * i)
        bid_weighted += level.size * weight

    ask_weighted = 0.0
    for i, level in enumerate(asks[:10]):
        weight = 1.0 / (1.0 + 0.3 * i)
        ask_weighted += level.size * weight

    denom = bid_weighted + ask_weighted
    imbalance = (bid_weighted - ask_weighted) / denom if denom > 0 else 0.0
    imbalance = max(-1.0, min(1.0, imbalance))
    return best_bid, best_ask, mid_price, spread_bps, imbalance


def _synthesize_equity_book(
    spec: SymbolSpec,
    price: float,
    volume_24h: float,
    change_24h_pct: float,
    timestamp: float,
    market_state: str = "REGULAR",
    nbbo_bid: float | None = None,
    nbbo_ask: float | None = None,
    venue: str = "Yahoo/SyntheticL2",
) -> OrderBook:
    """Build a realistic US-equity L2 orderbook.

    Uses true NBBO bid/ask when provided (e.g. Alpaca IEX/SIP quotes), otherwise
    tiers spread & depth conservatively by actual daily dollar volume and session:
      - Mega-cap (>=$500M/day):  ~2 bps spread
      - Large/Mid ($25M-$500M):  ~5 bps spread
      - Small-cap ($5M-$25M):   ~14 bps spread
      - Illiquid (<$5M/day):    ~30 bps spread
      - Extended hours (PRE/POST): 2.5x wider spread, 0.35x depth
    """
    if price <= 0:
        return OrderBook(symbol=spec.symbol, venue=venue, timestamp=timestamp)

    dollar_vol = price * max(0.0, volume_24h)
    is_extended = market_state in ("PRE", "POST")

    if nbbo_bid is not None and nbbo_ask is not None and nbbo_bid > 0 and nbbo_ask >= nbbo_bid:
        best_bid_base = nbbo_bid
        best_ask_base = nbbo_ask
        half_spread = max((best_ask_base - best_bid_base) / 2.0, 10 ** (-spec.price_decimals))
    else:
        if dollar_vol >= 500_000_000.0:
            half_bps = 1.0
        elif dollar_vol >= 25_000_000.0:
            half_bps = 2.5
        elif dollar_vol >= 5_000_000.0:
            half_bps = 7.0
        else:
            half_bps = 15.0
        if is_extended:
            half_bps *= 2.5
        half_spread = max(price * (half_bps / 10000.0), 10 ** (-spec.price_decimals))
        best_bid_base = max(0.01, price - half_spread)
        best_ask_base = price + half_spread

    step = max(half_spread * 0.85, 10 ** (-spec.price_decimals))

    # Top-of-book depth scales realistically with daily liquidity (thinner for small-caps & extended hours)
    if dollar_vol >= 500_000_000.0:
        base_shares = max(150.0, min(2500.0, volume_24h / 55000.0))
    elif dollar_vol >= 25_000_000.0:
        base_shares = max(60.0, min(900.0, volume_24h / 45000.0))
    elif dollar_vol >= 5_000_000.0:
        base_shares = max(25.0, min(300.0, volume_24h / 35000.0))
    else:
        base_shares = max(10.0, min(80.0, (volume_24h / 25000.0) if volume_24h > 0 else 25.0))
    if is_extended:
        base_shares *= 0.35

    tilt = max(-0.15, min(0.15, change_24h_pct * 0.025))
    bid_scale = 1.0 + tilt
    ask_scale = 1.0 - tilt

    bids: list[OrderBookLevel] = []
    asks: list[OrderBookLevel] = []
    for i in range(15):
        bid_px = round(max(0.01, best_bid_base - i * step), spec.price_decimals)
        ask_px = round(best_ask_base + i * step, spec.price_decimals)
        depth_mult = 1.0 + 0.22 * i
        bid_sz = round(base_shares * depth_mult * bid_scale, spec.qty_decimals)
        ask_sz = round(base_shares * depth_mult * ask_scale, spec.qty_decimals)
        bids.append(OrderBookLevel(price=bid_px, size=bid_sz))
        asks.append(OrderBookLevel(price=ask_px, size=ask_sz))

    best_bid, best_ask, mid_price, spread_bps, imbalance = _compute_book_metrics(bids, asks)
    return OrderBook(
        symbol=spec.symbol,
        venue=venue,
        timestamp=timestamp,
        bids=bids,
        asks=asks,
        best_bid=best_bid,
        best_ask=best_ask,
        mid_price=mid_price,
        spread_bps=round(spread_bps, 4),
        imbalance=round(imbalance, 6),
    )


class MarketFeed:
    """Asynchronous multi-venue live market data client with resilient caching."""

    USER_AGENT = "Mozilla/5.0 MeridianQuant/1.0"

    def __init__(self, timeout: float = 8.0, max_concurrency: int = 6) -> None:
        self._timeout = timeout
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._client: httpx.AsyncClient | None = None
        self._latencies: deque[float] = deque(maxlen=120)

        self.ticks: dict[str, MarketTick] = {}
        self.orderbooks: dict[str, OrderBook] = {}
        self.candles: dict[tuple[str, Timeframe], list[Candle]] = {}
        self.macro_context: MacroContext = MacroContext()
        self.dynamic_specs: dict[str, SymbolSpec] = {}
        self.alpaca_client: Any = None

    def all_specs(self) -> list[SymbolSpec]:
        """Return core UNIVERSE specs plus any dynamically promoted radar stocks."""
        return list(UNIVERSE) + list(self.dynamic_specs.values())

    def get_spec(self, symbol: str) -> SymbolSpec | None:
        sym = symbol.strip().upper()
        return SYMBOL_MAP.get(sym) or self.dynamic_specs.get(sym)

    async def register_dynamic_symbol(
        self,
        symbol: str,
        name: str | None = None,
        sector: str = "All-Seeing Radar",
    ) -> SymbolSpec:
        """Promote any of the 10,338 US SEC equities into the live streaming pool."""
        sym = symbol.strip().upper()
        if sym in SYMBOL_MAP:
            return SYMBOL_MAP[sym]
        existing = self.dynamic_specs.get(sym)
        if existing is not None:
            return existing
        spec = SymbolSpec(
            symbol=sym,
            name=(name or sym).strip()[:48],
            asset_class="equity",
            sector=sector[:40],
            yahoo_symbol=sym,
            keywords=(sym.lower(),),
            price_decimals=2,
            qty_decimals=3,
        )
        self.dynamic_specs[sym] = spec
        await asyncio.gather(
            self._refresh_equity_symbol(spec),
            self.fetch_candles(sym, timeframe="5m"),
            self.fetch_candles(sym, timeframe="15m"),
            self.fetch_candles(sym, timeframe="1h"),
            return_exceptions=True,
        )
        return spec

    def unregister_dynamic_symbol(self, symbol: str) -> bool:
        """Remove a dynamically promoted equity from live streaming."""
        sym = symbol.strip().upper()
        if sym not in self.dynamic_specs:
            return False
        self.dynamic_specs.pop(sym, None)
        self.ticks.pop(sym, None)
        self.orderbooks.pop(sym, None)
        for tf in ("1m", "5m", "15m", "1h"):
            self.candles.pop((sym, tf), None)  # type: ignore[arg-type]
        return True

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                headers={
                    "User-Agent": self.USER_AGENT,
                    "Accept": "application/json",
                },
                timeout=httpx.Timeout(self._timeout),
                follow_redirects=True,
                limits=httpx.Limits(max_connections=24, max_keepalive_connections=12),
            )
        return self._client

    async def close(self) -> None:
        """Close the underlying async HTTP client."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def _request_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
    ) -> tuple[Any | None, float]:
        """Execute a rate-controlled GET request, tracking real HTTP latency in ms."""
        client = self._get_client()
        async with self._semaphore:
            t0 = time.perf_counter()
            try:
                resp = await client.get(url, params=params)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._latencies.append(elapsed_ms)
                if resp.status_code == 429:
                    logger.warning("Rate limited (429) on %s (%.1fms)", url, elapsed_ms)
                    return None, elapsed_ms
                if resp.status_code >= 400:
                    logger.warning(
                        "HTTP %d on %s (%.1fms): %s",
                        resp.status_code,
                        url,
                        elapsed_ms,
                        resp.text[:160],
                    )
                    return None, elapsed_ms
                return resp.json(), elapsed_ms
            except (httpx.HTTPError, ValueError) as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.warning("HTTP error fetching %s (%.1fms): %s", url, elapsed_ms, exc)
                return None, elapsed_ms
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.warning("Unexpected error fetching %s: %s", url, exc)
                return None, elapsed_ms

    async def initialize(self) -> None:
        """Preload initial candles (5m, 15m, 1h, 1m), ticks, orderbooks, and live macro context."""
        await asyncio.gather(
            self.refresh_ticks_and_books(),
            self.refresh_candles("5m"),
            return_exceptions=True,
        )
        await asyncio.gather(
            self.refresh_higher_timeframes(),
            self.refresh_candles("1m"),
            return_exceptions=True,
        )
        await self.refresh_macro()

    async def refresh_higher_timeframes(self) -> None:
        """Refresh higher-timeframe (15m and 1h) OHLCV candles for all universe symbols."""
        results = await asyncio.gather(
            self.refresh_candles("15m"),
            self.refresh_candles("1h"),
            return_exceptions=True,
        )
        for res in results:
            if isinstance(res, Exception):
                logger.warning("Higher-timeframe candle refresh error: %s", res)

    async def refresh_macro(self, avg_news_sentiment: float = 0.0) -> MacroContext:
        """Fetch live EUR/USD FX, Crypto Fear & Greed Index, and compute 1h crypto breadth/returns."""
        (fx_data, _), (fg_data, _) = await asyncio.gather(
            self._request_json(EUR_FX_URL),
            self._request_json(FEAR_GREED_URL),
        )

        # 1. Live EUR/USD rate (fallback to previous valid rate or 1.08)
        eur_usd_rate = (
            self.macro_context.eur_usd_rate
            if self.macro_context.eur_usd_rate > 0
            else 1.08
        )
        if isinstance(fx_data, dict):
            try:
                raw_rate = fx_data["data"]["rates"]["USD"]
                parsed_rate = float(raw_rate)
                if 0.5 < parsed_rate < 3.0:
                    eur_usd_rate = round(parsed_rate, 6)
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("Failed parsing EUR/USD FX rate: %s", exc)

        # 2. Live Crypto Fear & Greed Index (Alternative.me)
        fg_value = self.macro_context.fear_greed_value
        fg_label = self.macro_context.fear_greed_label
        fg_delta_24h = self.macro_context.fear_greed_delta_24h
        if isinstance(fg_data, dict):
            entries = fg_data.get("data")
            if isinstance(entries, list) and entries:
                try:
                    latest_val = int(entries[0]["value"])
                    fg_value = max(0, min(100, latest_val))
                    fg_label = str(entries[0].get("value_classification") or fg_label)
                    if len(entries) >= 2 and entries[1].get("value") is not None:
                        prev_val = int(entries[1]["value"])
                        fg_delta_24h = fg_value - prev_val
                    else:
                        fg_delta_24h = 0
                except (KeyError, IndexError, TypeError, ValueError) as exc:
                    logger.warning("Failed parsing Fear & Greed index: %s", exc)

        # 3. Crypto 1h Breadth (% above 21-bar 1h EMA) & Median 1h Return
        above_ema_count = 0
        breadth_samples = 0
        returns_1h: list[float] = []

        for sym in CRYPTO_SYMBOLS:
            candles_1h = self.candles.get((sym, "1h")) or []
            if not candles_1h:
                continue
            closes = [c.close for c in candles_1h if c.close > 0]
            if not closes:
                continue
            ema_21 = _compute_ema_latest(closes, period=21)
            if ema_21 is not None and ema_21 > 0:
                breadth_samples += 1
                if closes[-1] > ema_21:
                    above_ema_count += 1

            if len(candles_1h) >= 2 and candles_1h[-2].close > 0:
                bar_ret = ((candles_1h[-1].close - candles_1h[-2].close) / candles_1h[-2].close) * 100.0
                returns_1h.append(bar_ret)
            elif candles_1h[-1].open > 0:
                bar_ret = ((candles_1h[-1].close - candles_1h[-1].open) / candles_1h[-1].open) * 100.0
                returns_1h.append(bar_ret)

        if breadth_samples > 0:
            crypto_breadth_pct = round((above_ema_count / breadth_samples) * 100.0, 2)
        else:
            crypto_breadth_pct = self.macro_context.crypto_breadth_pct

        if returns_1h:
            median_1h_return_pct = round(float(statistics.median(returns_1h)), 4)
        else:
            median_1h_return_pct = self.macro_context.median_1h_return_pct

        clamped_sentiment = round(max(-1.0, min(1.0, float(avg_news_sentiment))), 4)

        # 4. Live Cross-Asset Macro Gauges: VIX, US 10Y Yield, WTI Crude Oil, Gold Futures
        async def _yahoo_last(ticker_enc: str, fallback: float | None) -> float | None:
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker_enc}"
            payload, _ = await self._request_json(url, params={"interval": "1d", "range": "5d"})
            if not isinstance(payload, dict):
                return fallback
            try:
                res = (payload.get("chart") or {}).get("result") or []
                if not res:
                    return fallback
                meta = res[0].get("meta") or {}
                px = meta.get("regularMarketPrice")
                if px is not None and float(px) > 0:
                    return round(float(px), 2)
            except Exception:
                pass
            return fallback

        vix_val, us10y_val, oil_val, gold_val = await asyncio.gather(
            _yahoo_last("%5EVIX", self.macro_context.vix),
            _yahoo_last("%5ETNX", self.macro_context.us10y_yield),
            _yahoo_last("CL=F", self.macro_context.crude_oil),
            _yahoo_last("GC=F", self.macro_context.gold_price),
        )

        self.macro_context = MacroContext(
            eur_usd_rate=eur_usd_rate,
            fear_greed_value=fg_value,
            fear_greed_label=fg_label,
            fear_greed_delta_24h=fg_delta_24h,
            crypto_breadth_pct=crypto_breadth_pct,
            median_1h_return_pct=median_1h_return_pct,
            avg_news_sentiment=clamped_sentiment,
            vix=vix_val,
            us10y_yield=us10y_val,
            crude_oil=oil_val,
            gold_price=gold_val,
            updated_at=time.time(),
        )
        return self.macro_context

    async def refresh_ticks_and_books(self) -> dict[str, MarketTick]:
        """Fetch live ticks and L2 orderbooks for crypto and quotes for equities."""
        kraken_map = await self._fetch_kraken_tickers_batch()

        crypto_tasks = [
            self._refresh_crypto_symbol(SYMBOL_MAP[sym], kraken_map.get(sym))
            for sym in CRYPTO_SYMBOLS
        ]
        equity_specs = [SYMBOL_MAP[sym] for sym in EQUITY_SYMBOLS] + list(
            self.dynamic_specs.values()
        )
        equity_tasks = [self._refresh_equity_symbol(spec) for spec in equity_specs]

        results = await asyncio.gather(*crypto_tasks, *equity_tasks, return_exceptions=True)
        for res in results:
            if isinstance(res, Exception):
                logger.warning("Symbol tick refresh raised exception: %s", res)

        return dict(self.ticks)

    async def _fetch_kraken_tickers_batch(self) -> dict[str, dict[str, Any]]:
        """Fetch all crypto pairs from Kraken in a single batched call."""
        pairs = [
            SYMBOL_MAP[sym].kraken_pair
            for sym in CRYPTO_SYMBOLS
            if SYMBOL_MAP[sym].kraken_pair
        ]
        if not pairs:
            return {}

        url = f"{KRAKEN_BASE_URL}/Ticker"
        data, _ = await self._request_json(url, params={"pair": ",".join(pairs)})
        if not isinstance(data, dict) or data.get("error"):
            if isinstance(data, dict) and data.get("error"):
                logger.warning("Kraken ticker API error: %s", data.get("error"))
            return {}

        result = data.get("result")
        if not isinstance(result, dict):
            return {}

        mapped: dict[str, dict[str, Any]] = {}
        for k_key, payload in result.items():
            if not isinstance(payload, dict):
                continue
            sym = KRAKEN_CANONICAL_TO_SYMBOL.get(k_key)
            if sym is None:
                # Fallback heuristic for Kraken X/Z prefixed pair names
                normalized = k_key.replace("XXBT", "XBT").replace("XETH", "ETH").replace("XXRP", "XRP").replace("ZUSD", "USD")
                sym = KRAKEN_CANONICAL_TO_SYMBOL.get(normalized)
            if sym:
                mapped[sym] = payload
        return mapped

    @staticmethod
    def _parse_kraken_price(payload: dict[str, Any] | None) -> float | None:
        if not payload:
            return None
        try:
            last_arr = payload.get("c")
            if isinstance(last_arr, list) and last_arr:
                val = float(last_arr[0])
                if val > 0:
                    return val
        except (TypeError, ValueError):
            pass
        return None

    async def _refresh_crypto_symbol(
        self,
        spec: SymbolSpec,
        kraken_payload: dict[str, Any] | None,
    ) -> None:
        """Fetch Coinbase L2 orderbook + 24h stats/ticker with Kraken cross-venue verification."""
        if not spec.coinbase_id:
            return

        book_url = f"{COINBASE_BASE_URL}/products/{spec.coinbase_id}/book"
        stats_url = f"{COINBASE_BASE_URL}/products/{spec.coinbase_id}/stats"
        ticker_url = f"{COINBASE_BASE_URL}/products/{spec.coinbase_id}/ticker"

        (book_data, book_lat), (stats_data, stats_lat) = await asyncio.gather(
            self._request_json(book_url, params={"level": 2}),
            self._request_json(stats_url),
        )

        now = time.time()
        kraken_price = self._parse_kraken_price(kraken_payload)

        # Parse Coinbase L2 orderbook
        orderbook: OrderBook | None = None
        if isinstance(book_data, dict) and book_data.get("bids") and book_data.get("asks"):
            bids: list[OrderBookLevel] = []
            asks: list[OrderBookLevel] = []
            for row in book_data.get("bids", [])[:15]:
                try:
                    bids.append(OrderBookLevel(price=float(row[0]), size=float(row[1])))
                except (IndexError, TypeError, ValueError):
                    continue
            for row in book_data.get("asks", [])[:15]:
                try:
                    asks.append(OrderBookLevel(price=float(row[0]), size=float(row[1])))
                except (IndexError, TypeError, ValueError):
                    continue

            bids.sort(key=lambda lvl: lvl.price, reverse=True)
            asks.sort(key=lambda lvl: lvl.price)

            if bids and asks:
                best_bid, best_ask, mid_price, spread_bps, imbalance = _compute_book_metrics(bids, asks)
                orderbook = OrderBook(
                    symbol=spec.symbol,
                    venue="Coinbase",
                    timestamp=now,
                    bids=bids,
                    asks=asks,
                    best_bid=best_bid,
                    best_ask=best_ask,
                    mid_price=mid_price,
                    spread_bps=round(spread_bps, 4),
                    imbalance=round(imbalance, 6),
                )
                self.orderbooks[spec.symbol] = orderbook

        # Parse Coinbase 24h stats; if missing, try /ticker
        open_24h = 0.0
        high_24h = 0.0
        low_24h = 0.0
        volume_24h = 0.0
        last_price = 0.0
        latency_ms = book_lat if book_data is not None else stats_lat

        if isinstance(stats_data, dict) and stats_data.get("last"):
            try:
                open_24h = float(stats_data.get("open") or 0.0)
                high_24h = float(stats_data.get("high") or 0.0)
                low_24h = float(stats_data.get("low") or 0.0)
                last_price = float(stats_data.get("last") or 0.0)
                volume_24h = float(stats_data.get("volume") or 0.0)
                latency_ms = (book_lat + stats_lat) / 2.0 if book_data is not None else stats_lat
            except (TypeError, ValueError):
                last_price = 0.0

        ticker_bid = 0.0
        ticker_ask = 0.0
        if last_price <= 0 or orderbook is None:
            ticker_data, ticker_lat = await self._request_json(ticker_url)
            if isinstance(ticker_data, dict) and ticker_data.get("price"):
                try:
                    last_price = float(ticker_data["price"])
                    ticker_bid = float(ticker_data.get("bid") or last_price)
                    ticker_ask = float(ticker_data.get("ask") or last_price)
                    if volume_24h <= 0:
                        volume_24h = float(ticker_data.get("volume") or 0.0)
                    latency_ms = ticker_lat
                except (TypeError, ValueError):
                    pass

        # If Coinbase succeeded (book or stats/ticker)
        if last_price > 0 or (orderbook is not None and orderbook.mid_price > 0):
            bid = orderbook.best_bid if orderbook else (ticker_bid or last_price)
            ask = orderbook.best_ask if orderbook else (ticker_ask or last_price)
            price = last_price if last_price > 0 else (orderbook.mid_price if orderbook else 0.0)
            mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else price
            spread_bps = ((ask - bid) / mid) * 10000.0 if (mid > 0 and ask >= bid) else 0.0

            if open_24h <= 0:
                cached = self.candles.get((spec.symbol, "1h")) or self.candles.get((spec.symbol, "5m"))
                if cached:
                    open_24h = cached[0].open
            change_24h_pct = ((price - open_24h) / open_24h) * 100.0 if open_24h > 0 else 0.0
            if high_24h <= 0:
                high_24h = price
            if low_24h <= 0:
                low_24h = price

            cross_spread_bps: float | None = None
            if kraken_price is not None and kraken_price > 0:
                cross_spread_bps = round(((price - kraken_price) / kraken_price) * 10000.0, 4)

            self.ticks[spec.symbol] = MarketTick(
                symbol=spec.symbol,
                name=spec.name,
                asset_class="crypto",
                venue="Coinbase",
                price=round(price, spec.price_decimals),
                bid=round(bid, spec.price_decimals),
                ask=round(ask, spec.price_decimals),
                spread_bps=round(spread_bps, 4),
                change_24h_pct=round(change_24h_pct, 4),
                volume_24h=round(volume_24h, 4),
                high_24h=round(high_24h, spec.price_decimals),
                low_24h=round(low_24h, spec.price_decimals),
                timestamp=now,
                latency_ms=round(latency_ms, 2),
                cross_venue_price=round(kraken_price, spec.price_decimals) if kraken_price else None,
                cross_venue_spread_bps=cross_spread_bps,
                market_open=True,
                market_state="24/7",
            )
            return

        # Fallback to Kraken ticker if Coinbase is unavailable
        if kraken_payload and kraken_price and kraken_price > 0:
            try:
                bid = float(kraken_payload["b"][0])
                ask = float(kraken_payload["a"][0])
                open_px = float(kraken_payload.get("o") or kraken_price)
                high_px = float(kraken_payload["h"][1])
                low_px = float(kraken_payload["l"][1])
                vol_24h = float(kraken_payload["v"][1])
                mid = (bid + ask) / 2.0
                spread_bps = ((ask - bid) / mid) * 10000.0 if mid > 0 else 0.0
                chg_pct = ((kraken_price - open_px) / open_px) * 100.0 if open_px > 0 else 0.0

                self.ticks[spec.symbol] = MarketTick(
                    symbol=spec.symbol,
                    name=spec.name,
                    asset_class="crypto",
                    venue="Kraken",
                    price=round(kraken_price, spec.price_decimals),
                    bid=round(bid, spec.price_decimals),
                    ask=round(ask, spec.price_decimals),
                    spread_bps=round(spread_bps, 4),
                    change_24h_pct=round(chg_pct, 4),
                    volume_24h=round(vol_24h, 4),
                    high_24h=round(high_px, spec.price_decimals),
                    low_24h=round(low_px, spec.price_decimals),
                    timestamp=now,
                    latency_ms=round(latency_ms, 2),
                    cross_venue_price=round(kraken_price, spec.price_decimals),
                    cross_venue_spread_bps=0.0,
                    market_open=True,
                    market_state="24/7",
                )
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                logger.warning("Failed Kraken fallback tick parse for %s: %s", spec.symbol, exc)

    async def _refresh_equity_symbol(self, spec: SymbolSpec) -> None:
        """Fetch live equity quote from Yahoo Finance (with true PRE/POST prices) and optional Alpaca NBBO."""
        if not spec.yahoo_symbol:
            return

        url = f"{YAHOO_CHART_URL}/{spec.yahoo_symbol}"
        data, latency_ms = await self._request_json(
            url, params={"interval": "1m", "range": "1d", "includePrePost": "true"}
        )
        if not isinstance(data, dict):
            return

        try:
            results = data.get("chart", {}).get("result")
            if not results or not isinstance(results, list):
                return
            result = results[0]
            meta = result.get("meta") or {}

            reg_price = float(meta.get("regularMarketPrice") or 0.0)
            if reg_price <= 0:
                return

            prev_close = float(meta.get("previousClose") or meta.get("chartPreviousClose") or reg_price)
            volume_24h = float(meta.get("regularMarketVolume") or 0.0)
            high_24h = float(meta.get("regularMarketDayHigh") or reg_price)
            low_24h = float(meta.get("regularMarketDayLow") or reg_price)

            now = time.time()
            raw_state = meta.get("marketState")
            if raw_state is not None and str(raw_state).strip():
                state_upper = str(raw_state).strip().upper()
                if state_upper in ("PRE", "PREPRE"):
                    market_state = "PRE"
                elif state_upper in ("POST", "POSTPOST"):
                    market_state = "POST"
                elif state_upper == "REGULAR":
                    market_state = "REGULAR"
                else:
                    market_state = "CLOSED"
            else:
                tp = meta.get("currentTradingPeriod") or {}
                reg = tp.get("regular") or {}
                pre = tp.get("pre") or {}
                post = tp.get("post") or {}
                if (
                    reg.get("start") is not None
                    and reg.get("end") is not None
                    and float(reg["start"]) <= now <= float(reg["end"])
                ):
                    market_state = "REGULAR"
                elif (
                    pre.get("start") is not None
                    and pre.get("end") is not None
                    and float(pre["start"]) <= now <= float(pre["end"])
                ):
                    market_state = "PRE"
                elif (
                    post.get("start") is not None
                    and post.get("end") is not None
                    and float(post["start"]) <= now <= float(post["end"])
                ):
                    market_state = "POST"
                else:
                    market_state = "CLOSED"
            market_open = market_state == "REGULAR"

            # Extract latest intraday bar close/timestamp as fallback for true PRE/POST pricing
            timestamps = result.get("timestamp") or []
            quotes_arr = ((result.get("indicators") or {}).get("quote") or [{}])[0]
            closes_arr = quotes_arr.get("close") or []
            latest_bar_close: float | None = None
            latest_bar_ts: float | None = None
            for ts_v, c_v in zip(reversed(timestamps), reversed(closes_arr)):
                if c_v is not None and float(c_v) > 0:
                    latest_bar_close = float(c_v)
                    latest_bar_ts = float(ts_v) if ts_v is not None else None
                    break

            # Select the true live price for the active trading session (never fill PRE/POST at stale regular close!)
            price = reg_price
            quote_ts: float | None = (
                float(meta["regularMarketTime"]) if meta.get("regularMarketTime") is not None else latest_bar_ts
            )
            if market_state == "PRE":
                pre_px = meta.get("preMarketPrice")
                if pre_px is not None and float(pre_px) > 0:
                    price = float(pre_px)
                    if meta.get("preMarketTime") is not None:
                        quote_ts = float(meta["preMarketTime"])
                elif latest_bar_close is not None:
                    price = latest_bar_close
                    quote_ts = latest_bar_ts
            elif market_state == "POST":
                post_px = meta.get("postMarketPrice")
                if post_px is not None and float(post_px) > 0:
                    price = float(post_px)
                    if meta.get("postMarketTime") is not None:
                        quote_ts = float(meta["postMarketTime"])
                elif latest_bar_close is not None:
                    price = latest_bar_close
                    quote_ts = latest_bar_ts

            if prev_close > 0:
                change_24h_pct = ((price - prev_close) / prev_close) * 100.0
            elif meta.get("regularMarketChangePercent") is not None:
                change_24h_pct = float(meta["regularMarketChangePercent"])
            else:
                change_24h_pct = 0.0

            # Optional real US-equity NBBO bid/ask from Alpaca Paper Market Data API when configured
            nbbo_bid: float | None = None
            nbbo_ask: float | None = None
            venue_label = "Yahoo Finance"
            book_venue = "Yahoo/SyntheticL2"
            if self.alpaca_client is not None and getattr(self.alpaca_client, "is_configured", False):
                nbbo = await self.alpaca_client.fetch_latest_nbbo(spec.symbol)
                if nbbo and nbbo.get("bid", 0.0) > 0 and nbbo.get("ask", 0.0) >= nbbo["bid"]:
                    nbbo_bid = float(nbbo["bid"])
                    nbbo_ask = float(nbbo["ask"])
                    if market_state in ("REGULAR", "PRE", "POST"):
                        price = round((nbbo_bid + nbbo_ask) / 2.0, spec.price_decimals)
                        quote_ts = now
                    venue_label = "Alpaca NBBO"
                    book_venue = "Alpaca/NBBO"

            dollar_volume_24h = round(price * max(0.0, volume_24h), 2)
            book = _synthesize_equity_book(
                spec=spec,
                price=price,
                volume_24h=volume_24h,
                change_24h_pct=change_24h_pct,
                timestamp=now,
                market_state=market_state,
                nbbo_bid=nbbo_bid,
                nbbo_ask=nbbo_ask,
                venue=book_venue,
            )
            self.orderbooks[spec.symbol] = book

            self.ticks[spec.symbol] = MarketTick(
                symbol=spec.symbol,
                name=spec.name,
                asset_class="equity",
                venue=venue_label,
                price=round(price, spec.price_decimals),
                bid=book.best_bid,
                ask=book.best_ask,
                spread_bps=book.spread_bps,
                change_24h_pct=round(change_24h_pct, 4),
                volume_24h=round(volume_24h, 2),
                high_24h=round(high_24h, spec.price_decimals),
                low_24h=round(low_24h, spec.price_decimals),
                timestamp=now,
                latency_ms=round(latency_ms, 2),
                cross_venue_price=None,
                cross_venue_spread_bps=None,
                market_open=market_open,
                market_state=market_state,
                quote_timestamp=quote_ts,
                dollar_volume_24h=dollar_volume_24h,
            )
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            logger.warning("Failed parsing Yahoo equity quote for %s: %s", spec.symbol, exc)

    async def refresh_candles(self, timeframe: Timeframe = "5m") -> None:
        """Refresh OHLCV candle caches for all active symbols in the universe + dynamic radar."""
        tasks = [self.fetch_candles(spec.symbol, timeframe=timeframe) for spec in self.all_specs()]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for res in results:
            if isinstance(res, Exception):
                logger.warning("Candle refresh error (%s): %s", timeframe, res)

    async def fetch_candles(
        self,
        symbol: str,
        timeframe: Timeframe = "5m",
        limit: int = 240,
    ) -> list[Candle]:
        """Fetch real OHLCV candles sorted oldest->newest, falling back gracefully on errors."""
        spec = self.get_spec(symbol)
        if spec is None:
            logger.warning("Unknown symbol requested for candles: %s", symbol)
            return []

        candles: list[Candle] = []
        if spec.asset_class == "crypto":
            candles = await self._fetch_coinbase_candles(spec, timeframe, limit)
            if not candles:
                logger.warning("Coinbase candles unavailable for %s (%s); trying Kraken OHLC", symbol, timeframe)
                candles = await self._fetch_kraken_candles(spec, timeframe, limit)
            if not candles and spec.yahoo_symbol:
                logger.warning("Kraken candles unavailable for %s (%s); trying Yahoo Finance", symbol, timeframe)
                candles = await self._fetch_yahoo_candles(spec, timeframe, limit)
        else:
            candles = await self._fetch_yahoo_candles(spec, timeframe, limit)

        if candles:
            self.candles[(symbol, timeframe)] = candles
            return candles

        return list(self.candles.get((symbol, timeframe), []))

    async def _fetch_coinbase_candles(
        self,
        spec: SymbolSpec,
        timeframe: Timeframe,
        limit: int,
    ) -> list[Candle]:
        if not spec.coinbase_id:
            return []
        granularity = COINBASE_GRANULARITY.get(timeframe, 300)
        url = f"{COINBASE_BASE_URL}/products/{spec.coinbase_id}/candles"
        data, _ = await self._request_json(url, params={"granularity": granularity})
        if not isinstance(data, list) or not data:
            return []

        by_ts: dict[int, Candle] = {}
        for row in data:
            if not isinstance(row, list) or len(row) < 6:
                continue
            try:
                # Coinbase format: [time, low, high, open, close, volume]
                ts = int(row[0])
                low_v = float(row[1])
                high_v = float(row[2])
                open_v = float(row[3])
                close_v = float(row[4])
                vol_v = float(row[5])
                if open_v <= 0 or close_v <= 0 or high_v <= 0 or low_v <= 0:
                    continue
                high_v = max(high_v, open_v, close_v)
                low_v = min(low_v, open_v, close_v)
                by_ts[ts] = Candle(
                    timestamp=ts,
                    open=open_v,
                    high=high_v,
                    low=low_v,
                    close=close_v,
                    volume=max(0.0, vol_v),
                )
            except (TypeError, ValueError):
                continue

        ordered = [by_ts[ts] for ts in sorted(by_ts.keys())]
        return ordered[-limit:] if limit > 0 else ordered

    async def _fetch_kraken_candles(
        self,
        spec: SymbolSpec,
        timeframe: Timeframe,
        limit: int,
    ) -> list[Candle]:
        if not spec.kraken_pair:
            return []
        interval = KRAKEN_INTERVAL.get(timeframe, 5)
        url = f"{KRAKEN_BASE_URL}/OHLC"
        data, _ = await self._request_json(url, params={"pair": spec.kraken_pair, "interval": interval})
        if not isinstance(data, dict) or data.get("error"):
            return []

        result = data.get("result")
        if not isinstance(result, dict):
            return []

        rows: list[Any] | None = None
        for key, val in result.items():
            if key != "last" and isinstance(val, list):
                rows = val
                break
        if not rows:
            return []

        by_ts: dict[int, Candle] = {}
        for row in rows:
            if not isinstance(row, list) or len(row) < 7:
                continue
            try:
                # Kraken OHLC: [time, open, high, low, close, vwap, volume, count]
                ts = int(row[0])
                open_v = float(row[1])
                high_v = float(row[2])
                low_v = float(row[3])
                close_v = float(row[4])
                vol_v = float(row[6])
                if open_v <= 0 or close_v <= 0 or high_v <= 0 or low_v <= 0:
                    continue
                high_v = max(high_v, open_v, close_v)
                low_v = min(low_v, open_v, close_v)
                by_ts[ts] = Candle(
                    timestamp=ts,
                    open=open_v,
                    high=high_v,
                    low=low_v,
                    close=close_v,
                    volume=max(0.0, vol_v),
                )
            except (TypeError, ValueError):
                continue

        ordered = [by_ts[ts] for ts in sorted(by_ts.keys())]
        return ordered[-limit:] if limit > 0 else ordered

    async def _fetch_yahoo_candles(
        self,
        spec: SymbolSpec,
        timeframe: Timeframe,
        limit: int,
    ) -> list[Candle]:
        if not spec.yahoo_symbol:
            return []
        interval, rng = YAHOO_TIMEFRAME_MAP.get(timeframe, ("5m", "5d"))
        url = f"{YAHOO_CHART_URL}/{spec.yahoo_symbol}"
        data, _ = await self._request_json(url, params={"interval": interval, "range": rng})
        if not isinstance(data, dict):
            return []

        try:
            results = data.get("chart", {}).get("result")
            if not results or not isinstance(results, list):
                return []
            chart = results[0]
            timestamps = chart.get("timestamp") or []
            quotes = (chart.get("indicators") or {}).get("quote") or []
            if not timestamps or not quotes:
                return []
            q = quotes[0]
            opens = q.get("open") or []
            highs = q.get("high") or []
            lows = q.get("low") or []
            closes = q.get("close") or []
            volumes = q.get("volume") or []

            n = min(len(timestamps), len(opens), len(highs), len(lows), len(closes))
            by_ts: dict[int, Candle] = {}
            for i in range(n):
                o, h, l, c = opens[i], highs[i], lows[i], closes[i]
                if o is None or h is None or l is None or c is None:
                    continue
                open_v = float(o)
                high_v = float(h)
                low_v = float(l)
                close_v = float(c)
                if open_v <= 0 or close_v <= 0 or high_v <= 0 or low_v <= 0:
                    continue
                vol_raw = volumes[i] if i < len(volumes) else 0.0
                vol_v = float(vol_raw) if vol_raw is not None else 0.0
                ts = int(timestamps[i])
                high_v = max(high_v, open_v, close_v)
                low_v = min(low_v, open_v, close_v)
                by_ts[ts] = Candle(
                    timestamp=ts,
                    open=open_v,
                    high=high_v,
                    low=low_v,
                    close=close_v,
                    volume=max(0.0, vol_v),
                )

            ordered = [by_ts[ts] for ts in sorted(by_ts.keys())]
            return ordered[-limit:] if limit > 0 else ordered
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            logger.warning("Failed parsing Yahoo candles for %s (%s): %s", spec.symbol, timeframe, exc)
            return []

    def get_tick(self, symbol: str) -> MarketTick | None:
        return self.ticks.get(symbol)

    def get_orderbook(self, symbol: str) -> OrderBook | None:
        return self.orderbooks.get(symbol)

    def get_cached_candles(self, symbol: str, timeframe: Timeframe = "5m") -> list[Candle]:
        return list(self.candles.get((symbol, timeframe), []))

    def get_all_ticks(self) -> dict[str, MarketTick]:
        return dict(self.ticks)

    def get_macro_context(self) -> MacroContext:
        return self.macro_context.model_copy()

    def get_avg_latency_ms(self) -> float:
        if not self._latencies:
            return 0.0
        return round(sum(self._latencies) / len(self._latencies), 2)
