"""Institutional Earnings & FOMC Macro Event Blackout Guard.

Protects the portfolio from unhedgeable binary overnight gap risk by:
  1. Checking scheduled US Federal Reserve FOMC decision windows (official 2026-2027 dates).
  2. Fetching & caching upcoming corporate earnings dates per US equity from Yahoo Finance
     calendar metadata, blocking new entries within `earnings_blackout_hours` (default 24h).
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

import httpx

logger = logging.getLogger("meridian.event_calendar")

# Official Federal Reserve FOMC announcement dates (YYYY-MM-DD, decision at 19:00 UTC / 18:00 UTC DST)
OFFICIAL_FOMC_DATES: tuple[str, ...] = (
    # 2026 scheduled FOMC meetings
    "2026-01-28",
    "2026-03-18",
    "2026-04-29",
    "2026-06-17",
    "2026-07-29",
    "2026-09-16",
    "2026-10-28",
    "2026-12-09",
    "2026-12-16",
    # 2027 scheduled FOMC meetings
    "2027-01-27",
    "2027-03-17",
    "2027-04-28",
    "2027-06-09",
    "2027-07-28",
    "2027-09-22",
    "2027-11-03",
    "2027-12-15",
)

YAHOO_CALENDAR_URL = "https://query2.finance.yahoo.com/v10/finance/quoteSummary/{symbol}"


class EventCalendarGuard:
    """Tracks upcoming corporate earnings & FOMC macro blackout windows."""

    CACHE_TTL_S = 12 * 3600.0  # Refresh earnings calendar at most every 12h per symbol

    def __init__(self, timeout: float = 6.0) -> None:
        self._client = httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 MeridianQuant/3.0",
                "Accept": "application/json",
            },
        )
        # symbol -> {"earnings_ts": float | None, "fetched_at": float}
        self._earnings_cache: dict[str, dict[str, Any]] = {}

    async def close(self) -> None:
        await self._client.aclose()

    def set_earnings_timestamp(self, symbol: str, earnings_ts: float | None, now: float | None = None) -> None:
        """Explicitly set or inject a known earnings epoch timestamp (useful for caching & testing)."""
        self._earnings_cache[symbol.strip().upper()] = {
            "earnings_ts": float(earnings_ts) if earnings_ts is not None else None,
            "fetched_at": now if now is not None else time.time(),
        }

    async def refresh_earnings_for_symbol(self, symbol: str) -> float | None:
        """Fetch next scheduled earnings timestamp from Yahoo Finance (graceful fallback on errors)."""
        sym = symbol.strip().upper()
        if "-" in sym or sym in ("SPY", "QQQ", "IWM", "DIA"):
            return None

        now = time.time()
        cached = self._earnings_cache.get(sym)
        if cached is not None and (now - float(cached.get("fetched_at", 0.0))) < self.CACHE_TTL_S:
            return cached.get("earnings_ts")

        earnings_ts: float | None = None
        try:
            resp = await self._client.get(
                YAHOO_CALENDAR_URL.format(symbol=sym),
                params={"modules": "calendarEvents"},
            )
            if resp.status_code == 200:
                payload = resp.json()
                res = ((payload.get("quoteSummary") or {}).get("result") or [{}])[0]
                cal = (res.get("calendarEvents") or {}).get("earnings") or {}
                dates = cal.get("earningsDate") or []
                if isinstance(dates, list) and dates:
                    first = dates[0]
                    raw_val = first.get("raw") if isinstance(first, dict) else first
                    if raw_val is not None and float(raw_val) > 0:
                        earnings_ts = float(raw_val)
        except Exception as exc:
            logger.debug("Earnings calendar lookup skipped for %s: %s", sym, exc)

        self._earnings_cache[sym] = {"earnings_ts": earnings_ts, "fetched_at": now}
        return earnings_ts

    @staticmethod
    def is_fomc_blackout(now: float | None = None, window_hours_before: float = 3.0, window_hours_after: float = 1.5) -> tuple[bool, str]:
        """Return (True, reason) if current UTC time is inside an official FOMC decision blackout window."""
        ts = now if now is not None else time.time()
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        today_str = dt.strftime("%Y-%m-%d")
        if today_str not in OFFICIAL_FOMC_DATES:
            return False, ""
        # FOMC decisions release at 18:00 UTC (summer DST) or 19:00 UTC (standard time)
        decision_hour = 18.0 if 4 <= dt.month <= 10 else 19.0
        current_hour = dt.hour + dt.minute / 60.0
        if (decision_hour - window_hours_before) <= current_hour <= (decision_hour + window_hours_after):
            return True, f"FOMC rate decision blackout ({today_str} ~{int(decision_hour):02d}:00 UTC)"
        return False, ""

    def check_entry_blackout(
        self,
        symbol: str,
        asset_class: str = "equity",
        now: float | None = None,
        earnings_blackout_hours: float = 24.0,
        fomc_blackout_enabled: bool = True,
    ) -> tuple[bool, str]:
        """Check whether a new entry should be blocked due to imminent earnings or FOMC decision."""
        ts = now if now is not None else time.time()

        if fomc_blackout_enabled:
            fomc_hit, fomc_reason = self.is_fomc_blackout(now=ts)
            if fomc_hit:
                return True, fomc_reason

        if asset_class != "equity":
            return False, ""

        sym = symbol.strip().upper()
        cached = self._earnings_cache.get(sym)
        if not cached:
            return False, ""

        earnings_ts = cached.get("earnings_ts")
        if earnings_ts is None:
            return False, ""

        hours_until = (float(earnings_ts) - ts) / 3600.0
        # Block from `earnings_blackout_hours` before until 4 hours after earnings release
        if -4.0 <= hours_until <= max(1.0, float(earnings_blackout_hours)):
            if hours_until >= 0:
                return True, f"Earnings blackout: {sym} reports in {hours_until:.1f}h (avoiding binary overnight gap risk)"
            return True, f"Post-earnings volatility cooldown: {sym} reported {abs(hours_until):.1f}h ago"
        return False, ""

    def get_upcoming_blackouts(self, now: float | None = None, horizon_days: float = 5.0) -> list[dict[str, Any]]:
        """Return upcoming earnings & FOMC blackout events within the next `horizon_days`."""
        ts = now if now is not None else time.time()
        items: list[dict[str, Any]] = []

        fomc_hit, fomc_reason = self.is_fomc_blackout(now=ts)
        if fomc_hit:
            items.append({"type": "FOMC", "symbol": "MACRO", "reason": fomc_reason, "active": True})

        for sym, rec in self._earnings_cache.items():
            e_ts = rec.get("earnings_ts")
            if e_ts is None:
                continue
            hours_until = (float(e_ts) - ts) / 3600.0
            if -4.0 <= hours_until <= horizon_days * 24.0:
                items.append(
                    {
                        "type": "EARNINGS",
                        "symbol": sym,
                        "hours_until": round(hours_until, 1),
                        "active": hours_until <= 24.0,
                        "reason": f"{sym} earnings in {hours_until:.1f}h" if hours_until >= 0 else f"{sym} just reported",
                    }
                )
        items.sort(key=lambda x: x.get("hours_until", 0.0))
        return items
