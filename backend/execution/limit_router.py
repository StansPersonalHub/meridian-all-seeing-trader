"""Passive Post-Only Maker Limit-Order Execution Router (PAPER ONLY).

Instead of blindly crossing the bid/ask spread as a market taker (paying full
spread + slippage + 6 bps taker fee), institutional desks route non-urgent entries
as passive resting limit orders inside the spread:
  - LONG limit price:  best_bid + 0.20 * spread (strictly <= mid_price)
  - SHORT limit price: best_ask - 0.20 * spread (strictly >= mid_price)

Strict anti-cheat paper fill rule:
  - A resting LONG limit fills as MAKER (4 bps fee, 0.0 bps adverse slippage) ONLY
    when the live exchange tick actually prints at or below `limit_price`.
  - A resting SHORT limit fills as MAKER ONLY when the live exchange tick actually
    prints at or above `limit_price`.
  - If the limit expires after `ttl_seconds` (default 45s) without touching, it is
    cleanly cancelled (avoiding chasing runaway moves).
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from backend.models import MarketRegime, MarketTick, OrderBook, PositionSide


@dataclass
class PendingLimitOrder:
    order_id: str
    symbol: str
    side: PositionSide
    quantity: float
    limit_price: float
    ref_mid_price: float
    stop_loss: float
    take_profit: float
    atr: float
    entry_score: float
    entry_regime: MarketRegime
    rationale: str
    agent_contributions: dict[str, float] = field(default_factory=dict)
    entry_agent_votes: dict[str, float] = field(default_factory=dict)
    created_at: float = 0.0
    expires_at: float = 0.0
    expected_edge_bps: float = 0.0
    vol_mult: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "symbol": self.symbol,
            "side": self.side,
            "quantity": self.quantity,
            "limit_price": round(self.limit_price, 6),
            "ref_mid_price": round(self.ref_mid_price, 6),
            "stop_loss": round(self.stop_loss, 6),
            "take_profit": round(self.take_profit, 6),
            "entry_score": round(self.entry_score, 2),
            "created_at": self.created_at,
            "expires_at": self.expires_at,
        }


class PassiveLimitRouter:
    """Tracks resting passive maker paper limit orders and evaluates strict tick-touch fills."""

    def __init__(self, default_ttl_seconds: float = 45.0) -> None:
        self.default_ttl_seconds = float(default_ttl_seconds)
        self.pending: dict[str, PendingLimitOrder] = {}
        self.total_routed: int = 0
        self.maker_fills: int = 0
        self.expired_count: int = 0
        self.cancelled_count: int = 0
        self.est_bps_saved_total: float = 0.0

    @staticmethod
    def compute_passive_limit_price(
        side: PositionSide,
        tick: MarketTick | None,
        orderbook: OrderBook | None,
        price_decimals: int = 2,
    ) -> tuple[float, float]:
        """Compute an honest passive inside-spread maker limit price and reference mid price."""
        best_bid = 0.0
        best_ask = 0.0
        mid = 0.0

        if orderbook is not None and orderbook.best_bid > 0.0 and orderbook.best_ask > 0.0:
            best_bid = float(orderbook.best_bid)
            best_ask = float(orderbook.best_ask)
            mid = float(orderbook.mid_price) if orderbook.mid_price > 0.0 else 0.5 * (best_bid + best_ask)
        elif tick is not None and tick.bid > 0.0 and tick.ask > 0.0:
            best_bid = float(tick.bid)
            best_ask = float(tick.ask)
            mid = 0.5 * (best_bid + best_ask)
        elif tick is not None and tick.price > 0.0:
            mid = float(tick.price)
            best_bid = mid * 0.9997
            best_ask = mid * 1.0003

        if mid <= 0.0:
            return 0.0, 0.0

        spread = max(0.0, best_ask - best_bid)
        if side == "LONG":
            # Rest passively near best bid (20% into spread, strictly <= mid)
            raw_limit = min(mid, best_bid + 0.20 * spread)
        else:
            # Rest passively near best ask (20% into spread, strictly >= mid)
            raw_limit = max(mid, best_ask - 0.20 * spread)

        return round(raw_limit, max(2, int(price_decimals))), mid

    def submit_limit(
        self,
        symbol: str,
        side: PositionSide,
        quantity: float,
        limit_price: float,
        ref_mid_price: float,
        stop_loss: float,
        take_profit: float,
        atr: float,
        entry_score: float,
        entry_regime: MarketRegime,
        rationale: str,
        agent_contributions: dict[str, float],
        entry_agent_votes: dict[str, float],
        expected_edge_bps: float = 0.0,
        vol_mult: float = 1.0,
        now: float | None = None,
        ttl_seconds: float | None = None,
    ) -> PendingLimitOrder | None:
        if symbol in self.pending or quantity <= 0.0 or limit_price <= 0.0:
            return None
        ts = now if now is not None else time.time()
        ttl = float(ttl_seconds) if ttl_seconds is not None else self.default_ttl_seconds
        order = PendingLimitOrder(
            order_id=f"LMT-{uuid.uuid4().hex[:8].upper()}",
            symbol=symbol,
            side=side,
            quantity=quantity,
            limit_price=limit_price,
            ref_mid_price=ref_mid_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            atr=atr,
            entry_score=entry_score,
            entry_regime=entry_regime,
            rationale=rationale,
            agent_contributions=dict(agent_contributions),
            entry_agent_votes=dict(entry_agent_votes),
            created_at=ts,
            expires_at=ts + max(5.0, ttl),
            expected_edge_bps=expected_edge_bps,
            vol_mult=vol_mult,
        )
        self.pending[symbol] = order
        self.total_routed += 1
        return order

    def cancel(self, symbol: str) -> bool:
        if symbol in self.pending:
            self.pending.pop(symbol, None)
            self.cancelled_count += 1
            return True
        return False

    def cancel_all(self) -> int:
        n = len(self.pending)
        self.pending.clear()
        self.cancelled_count += n
        return n

    def poll_fills(
        self,
        ticks: dict[str, MarketTick],
        now: float | None = None,
        taker_fee_bps: float = 6.0,
        maker_fee_bps: float = 4.0,
    ) -> tuple[list[PendingLimitOrder], list[PendingLimitOrder]]:
        """Evaluate all resting passive limits against live market ticks.

        Returns ``(filled_orders, expired_orders)``.
        """
        ts = now if now is not None else time.time()
        filled: list[PendingLimitOrder] = []
        expired: list[PendingLimitOrder] = []

        for sym in list(self.pending.keys()):
            order = self.pending[sym]
            tick = ticks.get(sym)
            touched = False
            if tick is not None and tick.price > 0.0:
                if order.side == "LONG":
                    # Honest passive fill: live market trade or ask touches/crosses our resting bid
                    check_px = min(tick.price, tick.ask) if tick.ask > 0.0 else tick.price
                    touched = check_px <= order.limit_price
                else:
                    # Honest passive fill: live market trade or bid touches/crosses our resting ask
                    check_px = max(tick.price, tick.bid) if tick.bid > 0.0 else tick.price
                    touched = check_px >= order.limit_price

            if touched:
                self.pending.pop(sym, None)
                self.maker_fills += 1
                # Saved = (taker_fee - maker_fee) + half-spread price improvement vs mid
                fee_save = max(0.0, taker_fee_bps - maker_fee_bps)
                px_save = (
                    abs(order.ref_mid_price - order.limit_price) / order.ref_mid_price * 10000.0
                    if order.ref_mid_price > 0.0
                    else 0.0
                )
                self.est_bps_saved_total += fee_save + px_save
                filled.append(order)
            elif ts >= order.expires_at:
                self.pending.pop(sym, None)
                self.expired_count += 1
                expired.append(order)

        return filled, expired

    def get_status(self) -> dict[str, Any]:
        completed = self.maker_fills + self.expired_count
        fill_rate = (self.maker_fills / completed * 100.0) if completed > 0 else 0.0
        avg_saved = (self.est_bps_saved_total / self.maker_fills) if self.maker_fills > 0 else 0.0
        return {
            "pending_count": len(self.pending),
            "pending_orders": [o.to_dict() for o in self.pending.values()],
            "total_routed": self.total_routed,
            "maker_fills": self.maker_fills,
            "expired_count": self.expired_count,
            "cancelled_count": self.cancelled_count,
            "maker_fill_rate_pct": round(fill_rate, 1),
            "avg_bps_saved_per_fill": round(avg_saved, 2),
            "total_bps_saved": round(self.est_bps_saved_total, 2),
        }
