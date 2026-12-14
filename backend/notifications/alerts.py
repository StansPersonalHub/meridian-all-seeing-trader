"""Live Telegram & Discord Notification Engine for Meridian All-Seeing Eye (PAPER ONLY).

Zero-dependency async notifier configured via optional environment variables:
  - DISCORD_WEBHOOK_URL   : Discord channel webhook URL (rich color-coded embeds)
  - TELEGRAM_BOT_TOKEN    : Telegram Bot API token (from @BotFather)
  - TELEGRAM_CHAT_ID      : Target Telegram chat/channel ID

All dispatches are non-blocking, rate-limited, and fail-safe so a network glitch
can never impact trading execution.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from typing import Any

import httpx

logger = logging.getLogger("meridian.alerts")


class NotificationManager:
    """Async Telegram + Discord alert dispatcher for trades, SEC Form 4 clusters, risk events, and daily summaries."""

    def __init__(
        self,
        discord_webhook_url: str | None = None,
        telegram_bot_token: str | None = None,
        telegram_chat_id: str | None = None,
        timeout: float = 6.0,
    ) -> None:
        self.discord_webhook_url: str = (
            discord_webhook_url
            if discord_webhook_url is not None
            else os.environ.get("DISCORD_WEBHOOK_URL", "")
        ).strip()
        self.telegram_bot_token: str = (
            telegram_bot_token
            if telegram_bot_token is not None
            else os.environ.get("TELEGRAM_BOT_TOKEN", "")
        ).strip()
        self.telegram_chat_id: str = (
            telegram_chat_id
            if telegram_chat_id is not None
            else os.environ.get("TELEGRAM_CHAT_ID", "")
        ).strip()
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self.sent_count: int = 0
        self.failed_count: int = 0
        self.last_sent_at: float = 0.0
        self.last_error: str | None = None
        self._dedupe: dict[str, float] = {}

    @property
    def discord_configured(self) -> bool:
        return bool(self.discord_webhook_url)

    @property
    def telegram_configured(self) -> bool:
        return bool(self.telegram_bot_token and self.telegram_chat_id)

    @property
    def is_configured(self) -> bool:
        return self.discord_configured or self.telegram_configured

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def get_status(self) -> dict[str, Any]:
        return {
            "configured": self.is_configured,
            "discord_configured": self.discord_configured,
            "telegram_configured": self.telegram_configured,
            "sent_count": self.sent_count,
            "failed_count": self.failed_count,
            "last_sent_at": self.last_sent_at,
            "last_error": self.last_error,
        }

    async def send_alert(
        self,
        title: str,
        body: str,
        level: str = "info",
        dedupe_key: str | None = None,
        dedupe_seconds: float = 0.0,
    ) -> bool:
        """Dispatch an alert to all configured channels (Discord & Telegram)."""
        if not self.is_configured:
            return False

        now = time.time()
        if dedupe_key and dedupe_seconds > 0.0:
            last = self._dedupe.get(dedupe_key, 0.0)
            if (now - last) < dedupe_seconds:
                return False
            self._dedupe[dedupe_key] = now

        color_map = {
            "pos": 0x2EB872,
            "neg": 0xE05252,
            "gold": 0xD4A853,
            "warn": 0xD99B38,
            "info": 0x6B9BD2,
        }
        embed_color = color_map.get(level, 0xD4A853)
        utc_stamp = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        ok_any = False
        client = self._get_client()

        if self.discord_configured:
            try:
                payload = {
                    "username": "Meridian All-Seeing Eye (PAPER)",
                    "embeds": [
                        {
                            "title": title[:240],
                            "description": body[:3800],
                            "color": embed_color,
                            "footer": {"text": f"PAPER TRADING ONLY · {utc_stamp}"},
                        }
                    ],
                }
                resp = await client.post(self.discord_webhook_url, json=payload)
                if 200 <= resp.status_code < 300:
                    ok_any = True
                else:
                    self.failed_count += 1
                    self.last_error = f"Discord HTTP {resp.status_code}"
            except Exception as exc:
                self.failed_count += 1
                self.last_error = f"Discord: {str(exc)[:100]}"
                logger.debug("Discord alert failed: %s", exc)

        if self.telegram_configured:
            try:
                tg_url = f"https://api.telegram.org/bot{self.telegram_bot_token}/sendMessage"
                text = f"*{title}*\n\n{body}\n\n_PAPER TRADING ONLY · {utc_stamp}_"
                resp = await client.post(
                    tg_url,
                    json={
                        "chat_id": self.telegram_chat_id,
                        "text": text[:4000],
                        "parse_mode": "Markdown",
                        "disable_web_page_preview": True,
                    },
                )
                if 200 <= resp.status_code < 300:
                    ok_any = True
                else:
                    self.failed_count += 1
                    self.last_error = f"Telegram HTTP {resp.status_code}"
            except Exception as exc:
                self.failed_count += 1
                self.last_error = f"Telegram: {str(exc)[:100]}"
                logger.debug("Telegram alert failed: %s", exc)

        if ok_any:
            self.sent_count += 1
            self.last_sent_at = now
            self.last_error = None
        return ok_any

    async def notify_trade_opened(
        self,
        symbol: str,
        side: str,
        qty: float,
        fill_price: float,
        stop_loss: float,
        take_profit: float,
        slippage_bps: float,
        why: str,
        vol_mult: float = 1.0,
    ) -> bool:
        title = f"PAPER OPEN · {side} {symbol} @ {fill_price:.2f}"
        body = (
            f"Qty: `{qty}` | SL: `{stop_loss:.2f}` | TP: `{take_profit:.2f}`\n"
            f"Slippage: `{slippage_bps:.2f} bps` | VIX Vol Target: `{vol_mult:.2f}x`\n"
            f"Why: {why[:400]}"
        )
        return await self.send_alert(title, body, level="pos" if side == "LONG" else "neg")

    async def notify_trade_closed(
        self,
        symbol: str,
        side: str,
        action: str,
        fill_price: float,
        realized_pnl: float,
        realized_pnl_pct: float,
        hold_seconds: float,
        nav: float,
        currency: str = "EUR",
    ) -> bool:
        ccy = "€" if currency == "EUR" else "$"
        mins = max(1, int(round(hold_seconds / 60.0)))
        title = f"PAPER {action} · {side} {symbol} ({realized_pnl:+.2f} {ccy} / {realized_pnl_pct:+.2f}%)"
        body = (
            f"Exit Fill: `{fill_price:.2f}` | Hold: `{mins}m`\n"
            f"Updated Paper NAV: `{ccy}{nav:,.2f}`"
        )
        return await self.send_alert(title, body, level="pos" if realized_pnl >= 0 else "neg")

    async def notify_sec_insider_cluster(
        self,
        symbol: str,
        company_name: str,
        cluster_count: int,
        price: float,
    ) -> bool:
        title = f"SEC Form 4 Insider Cluster · {symbol} ({cluster_count} filings)"
        body = f"Official SEC EDGAR detected `{cluster_count}` concurrent insider filings for **{company_name}** (`{symbol}`, `${price:.2f}`)."
        return await self.send_alert(
            title,
            body,
            level="gold",
            dedupe_key=f"sec_f4:{symbol}",
            dedupe_seconds=6 * 3600.0,
        )

    async def notify_daily_summary(
        self,
        experiment_id: str,
        nav: float,
        total_pnl: float,
        total_return_pct: float,
        win_rate_pct: float,
        closed_trades: int,
        open_positions: int,
        latest_hash: str,
        currency: str = "EUR",
    ) -> bool:
        ccy = "€" if currency == "EUR" else "$"
        title = f"Meridian Daily Close Brief · {experiment_id}"
        body = (
            f"Paper NAV: `{ccy}{nav:,.2f}` ({total_pnl:+.2f} {ccy} / `{total_return_pct:+.2f}%`)\n"
            f"Closed Trades: `{closed_trades}` | Win Rate: `{win_rate_pct:.1f}%` | Open Positions: `{open_positions}`\n"
            f"SHA-256 Chain Tip: `{latest_hash[:20]}...`"
        )
        return await self.send_alert(title, body, level="gold")
