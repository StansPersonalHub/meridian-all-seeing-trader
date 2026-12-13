"""Optional Alpaca Paper Trading API adapter (HARDCODED PAPER-ONLY).

When ``ALPACA_PAPER_API_KEY`` and ``ALPACA_PAPER_SECRET_KEY`` are set in the
environment, Meridian can:
  1. Fetch real US-equity NBBO bid/ask quotes from ``https://data.alpaca.markets``.
  2. Mirror simulated paper equity orders to Alpaca's official PAPER endpoint
     (``https://paper-api.alpaca.markets``) so every equity fill carries an
     externally verifiable broker order ID and timestamp in the SHA-256 audit chain.

HARD SAFETY INVARIANT:
  Any non-paper base URL (including ``api.alpaca.markets``) is unconditionally
  rejected with a ValueError. Real-money brokerage execution is impossible here.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

from backend.config import PAPER_TRADING_ONLY

logger = logging.getLogger("meridian.alpaca_paper")

ALPACA_PAPER_BASE_URL = "https://paper-api.alpaca.markets"
ALPACA_DATA_BASE_URL = "https://data.alpaca.markets"


class AlpacaPaperClient:
    """Strictly paper-only Alpaca adapter for NBBO quotes and optional mirrored paper fills."""

    def __init__(
        self,
        api_key: str | None = None,
        secret_key: str | None = None,
        base_url: str = ALPACA_PAPER_BASE_URL,
        timeout: float = 5.0,
    ) -> None:
        if not PAPER_TRADING_ONLY:
            raise RuntimeError("PAPER_TRADING_ONLY invariant must remain True")
        clean_base = (base_url or ALPACA_PAPER_BASE_URL).strip().rstrip("/")
        if "paper-api.alpaca.markets" not in clean_base.lower():
            raise ValueError(
                f"SAFETY BLOCK: Refusing non-paper Alpaca endpoint '{clean_base}'. "
                "Meridian is strictly PAPER TRADING ONLY."
            )
        self.base_url: str = clean_base
        self.data_url: str = ALPACA_DATA_BASE_URL
        self.api_key: str = (api_key if api_key is not None else os.environ.get("ALPACA_PAPER_API_KEY", "")).strip()
        self.secret_key: str = (
            secret_key if secret_key is not None else os.environ.get("ALPACA_PAPER_SECRET_KEY", "")
        ).strip()
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self.last_error: str | None = None
        self.account_status: str | None = None
        self.mirrored_orders_count: int = 0

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.secret_key)

    def _headers(self) -> dict[str, str]:
        return {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.secret_key,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self._timeout, headers=self._headers())
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def get_status(self) -> dict[str, Any]:
        return {
            "configured": self.is_configured,
            "mode": "PAPER_ONLY",
            "endpoint": self.base_url,
            "account_status": self.account_status,
            "mirrored_orders_count": self.mirrored_orders_count,
            "last_error": self.last_error,
        }

    async def verify_paper_account(self) -> dict[str, Any] | None:
        """Verify credentials against Alpaca's paper account endpoint."""
        if not self.is_configured:
            return None
        try:
            resp = await self._get_client().get(f"{self.base_url}/v2/account")
            if resp.status_code != 200:
                self.last_error = f"HTTP {resp.status_code}"
                return None
            data = resp.json()
            self.account_status = str(data.get("status", "ACTIVE"))
            self.last_error = None
            return {
                "status": self.account_status,
                "equity_usd": float(data.get("equity") or 0.0),
                "buying_power_usd": float(data.get("buying_power") or 0.0),
                "paper": True,
            }
        except Exception as exc:
            self.last_error = str(exc)[:120]
            logger.debug("Alpaca paper account verification failed: %s", exc)
            return None

    async def fetch_latest_nbbo(self, symbol: str) -> dict[str, float] | None:
        """Fetch real US-equity NBBO bid/ask quote from Alpaca Market Data API."""
        if not self.is_configured or "-" in symbol:
            return None
        sym = symbol.strip().upper()
        try:
            resp = await self._get_client().get(
                f"{self.data_url}/v2/stocks/{sym}/quotes/latest",
                params={"feed": "iex"},
            )
            if resp.status_code != 200:
                return None
            q = (resp.json() or {}).get("quote") or {}
            bp = float(q.get("bp") or 0.0)
            ap = float(q.get("ap") or 0.0)
            if bp > 0.0 and ap >= bp:
                return {
                    "bid": bp,
                    "ask": ap,
                    "bid_size": float(q.get("bs") or 0.0),
                    "ask_size": float(q.get("as") or 0.0),
                }
        except Exception as exc:
            logger.debug("Alpaca NBBO fetch failed for %s: %s", sym, exc)
        return None

    async def submit_paper_order(
        self,
        symbol: str,
        side: str,
        qty: float,
    ) -> dict[str, Any] | None:
        """Mirror a strictly simulated paper equity market order to Alpaca Paper API."""
        if not self.is_configured or "-" in symbol or qty <= 0.0:
            return None
        order_side = "buy" if side.upper() in ("BUY", "LONG") else "sell"
        payload = {
            "symbol": symbol.strip().upper(),
            "qty": str(round(qty, 4)),
            "side": order_side,
            "type": "market",
            "time_in_force": "day",
        }
        try:
            resp = await self._get_client().post(f"{self.base_url}/v2/orders", json=payload)
            if resp.status_code not in (200, 201):
                self.last_error = f"Order HTTP {resp.status_code}"
                logger.warning("Alpaca paper order mirror failed for %s: HTTP %s", symbol, resp.status_code)
                return None
            data = resp.json()
            self.mirrored_orders_count += 1
            self.last_error = None
            return {
                "alpaca_order_id": str(data.get("id", "")),
                "status": str(data.get("status", "")),
                "symbol": str(data.get("symbol", symbol)),
                "side": order_side,
                "submitted_at": str(data.get("submitted_at", "")),
                "paper": True,
            }
        except Exception as exc:
            self.last_error = str(exc)[:120]
            logger.warning("Alpaca paper order mirror error for %s: %s", symbol, exc)
            return None
