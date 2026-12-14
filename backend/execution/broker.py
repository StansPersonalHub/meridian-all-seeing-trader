"""Institutional paper-trading broker with L2 orderbook fill simulation,
drift-free LONG/SHORT collateral accounting, trailing stop ratcheting,
and per-agent performance attribution.
"""

from __future__ import annotations

import math
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from backend.config import DEFAULT_STRATEGY_WEIGHTS
from backend.models import (
    BotConfig,
    CompositeSignal,
    EquityPoint,
    MarketRegime,
    MarketTick,
    OrderBook,
    OrderSide,
    PerformanceMetrics,
    Position,
    PositionSide,
    TradeAction,
    TradeRecord,
)


AGENT_DISPLAY_NAMES: dict[str, str] = {
    "mtf_macro": "Multi-Timeframe & Macro",
    "trend": "Trend & Momentum",
    "mean_reversion": "Mean Reversion",
    "microstructure": "Orderbook Microstructure",
    "news_sentiment": "News & NLP Sentiment",
    "vol_breakout": "Volatility Breakout",
    "cross_asset": "Cross-Asset Lead/Lag",
}


class PaperBroker:
    """Simulated execution venue and portfolio accounting engine for paper trading."""

    def __init__(
        self,
        initial_capital: float = 5000.0,
        currency: str = "EUR",
        eur_usd_rate: float = 1.08,
    ) -> None:
        self.currency: str = (currency or "EUR").upper()
        self.eur_usd_rate: float = float(eur_usd_rate) if eur_usd_rate > 0.0 else 1.08
        self.initial_capital: float = float(initial_capital)
        self.cash: float = float(initial_capital)
        self.peak_nav: float = float(initial_capital)
        self.day_start_nav: float = float(initial_capital)
        self.day_start_date: str = self._utc_date_str()
        self.positions: dict[str, Position] = {}
        self.trades: list[TradeRecord] = []
        self.equity_curve: list[EquityPoint] = []
        self.cooldowns: dict[str, float] = {}
        self.kill_switch_active: bool = False
        self.active_experiment_id: str | None = None

        # Auxiliary metadata for open positions (trailing stop ATR, FX entry rate & agent attribution)
        self._entry_agent_contributions: dict[str, dict[str, float]] = {}
        self._position_atr: dict[str, float] = {}
        self._position_fx: dict[str, float] = {}
        self._default_config: BotConfig = BotConfig(
            initial_capital=self.initial_capital,
            currency=self.currency,
        )

    def set_fx_rate(self, eur_usd_rate: float) -> None:
        """Update live EUR/USD FX rate (1 EUR = X USD) for new executions and metrics."""
        if eur_usd_rate is not None and math.isfinite(eur_usd_rate) and 0.5 <= float(eur_usd_rate) <= 2.5:
            self.eur_usd_rate = float(eur_usd_rate)

    def _usd_to_acct(self, usd_val: float) -> float:
        """Convert a USD-quoted value to account currency (EUR or USD)."""
        if self.currency == "EUR":
            return usd_val / self.eur_usd_rate
        return usd_val

    def _effective_fx(self) -> float:
        """Return USD-per-account-unit conversion divisor for new positions."""
        return self.eur_usd_rate if self.currency == "EUR" else 1.0

    def _position_effective_fx(self, symbol: str) -> float:
        """Return the locked entry FX divisor for an open position to guarantee drift-free NAV."""
        if self.currency != "EUR":
            return 1.0
        fx = self._position_fx.get(symbol)
        if fx is not None and math.isfinite(fx) and fx > 0.0:
            return fx
        return self.eur_usd_rate

    @staticmethod
    def _utc_date_str(ts: float | None = None) -> str:
        dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
        return dt.strftime("%Y-%m-%d")

    def reset(self, initial_capital: float | None = None, currency: str | None = None) -> None:
        """Reset the paper account back to clean initial cash."""
        cap = float(initial_capital) if initial_capital is not None else self.initial_capital
        if currency is not None:
            self.currency = currency.upper()
        self.initial_capital = cap
        self.cash = cap
        self.peak_nav = cap
        self.day_start_nav = cap
        self.day_start_date = self._utc_date_str()
        self.positions.clear()
        self.trades.clear()
        self.equity_curve.clear()
        self.cooldowns.clear()
        self._entry_agent_contributions.clear()
        self._position_atr.clear()
        self._position_fx.clear()
        self.kill_switch_active = False
        self._default_config = BotConfig(initial_capital=cap, currency=self.currency)
        self.record_equity_point()

    def maybe_roll_day(self, now: float | None = None) -> None:
        """Roll day_start_nav when UTC date advances."""
        today = self._utc_date_str(now)
        if today != self.day_start_date:
            self.day_start_date = today
            self.day_start_nav = self.get_nav()

    def is_in_cooldown(self, symbol: str, now: float | None = None) -> bool:
        """Return True if symbol is currently within its post-close cooldown window."""
        ts = now if now is not None else time.time()
        return ts < self.cooldowns.get(symbol, 0.0)

    def get_unrealized_pnl(self) -> float:
        return sum(p.unrealized_pnl for p in self.positions.values())

    def get_realized_pnl(self) -> float:
        return sum(t.realized_pnl for t in self.trades if t.action != "OPEN")

    def get_gross_exposure(self) -> float:
        """Return total gross mark-to-market exposure in account currency."""
        total = 0.0
        for sym, pos in self.positions.items():
            mark = pos.current_price if pos.current_price > 0.0 else pos.entry_price
            fx = self._position_effective_fx(sym)
            total += abs((pos.quantity * mark) / fx)
        return total

    def get_nav(self) -> float:
        """Exact Net Asset Value in account currency across cash + LONG & SHORT collateralized positions.

        Identity:
            nav = cash + sum((pos.entry_price * pos.quantity) / fx + pos.unrealized_pnl)
                == initial_capital + sum(closed realized_pnl) + sum(open unrealized_pnl) - sum(open fees_paid)
        """
        pos_equity = sum(
            ((p.entry_price * p.quantity) / self._position_effective_fx(sym)) + p.unrealized_pnl
            for sym, p in self.positions.items()
        )
        return self.cash + pos_equity

    def get_max_drawdown_pct(self) -> float:
        """Compute peak-to-trough max drawdown % across equity curve and live NAV."""
        peak = self.initial_capital
        max_dd = 0.0
        for pt in self.equity_curve:
            if pt.nav > peak:
                peak = pt.nav
            if peak > 0.0:
                dd = (peak - pt.nav) / peak * 100.0
                if dd > max_dd:
                    max_dd = dd
            if pt.drawdown_pct > max_dd:
                max_dd = pt.drawdown_pct
        live_nav = self.get_nav()
        effective_peak = max(peak, self.peak_nav, live_nav)
        if effective_peak > 0.0:
            live_dd = (effective_peak - live_nav) / effective_peak * 100.0
            if live_dd > max_dd:
                max_dd = live_dd
        return max(0.0, max_dd)

    def _simulate_fill(
        self,
        side: OrderSide,
        quantity: float,
        ref_price: float,
        orderbook: OrderBook | None = None,
    ) -> tuple[float, float]:
        """Simulate realistic execution fill price and slippage (bps vs mid price).

        If a populated L2 orderbook is provided, walks asks (BUY) or bids (SELL) to
        compute the exact VWAP fill price and resulting slippage in basis points.
        If orderbook depth is insufficient or absent, applies a realistic market-impact
        slippage model: `2.0 + 0.5 * (notional / 50000)` bps.
        """
        if quantity <= 0.0 or ref_price <= 0.0:
            return ref_price, 0.0

        levels = None
        if orderbook is not None:
            raw_levels = orderbook.asks if side == "BUY" else orderbook.bids
            if raw_levels:
                # Guarantee proper price priority ordering
                levels = sorted(
                    (lvl for lvl in raw_levels if lvl.price > 0.0 and lvl.size > 0.0),
                    key=lambda x: x.price,
                    reverse=(side == "SELL"),
                )

        if levels and orderbook is not None:
            if orderbook.mid_price > 0.0:
                mid = orderbook.mid_price
            elif orderbook.best_bid > 0.0 and orderbook.best_ask > 0.0:
                mid = 0.5 * (orderbook.best_bid + orderbook.best_ask)
            else:
                mid = ref_price

            remaining = quantity
            total_cost = 0.0
            last_price = levels[0].price

            for lvl in levels:
                take = min(remaining, lvl.size)
                total_cost += take * lvl.price
                remaining -= take
                last_price = lvl.price
                if remaining <= 1e-12:
                    break

            if remaining > 1e-12:
                # Book exhausted: price remaining tail with linear size impact beyond deepest level
                tail_notional = remaining * last_price
                tail_slip_bps = 2.0 + 0.5 * (tail_notional / 50000.0)
                if side == "BUY":
                    tail_price = last_price * (1.0 + tail_slip_bps / 10000.0)
                else:
                    tail_price = last_price * (1.0 - tail_slip_bps / 10000.0)
                total_cost += remaining * tail_price

            vwap_fill = total_cost / quantity
            if side == "BUY":
                slippage_bps = ((vwap_fill - mid) / mid) * 10000.0
            else:
                slippage_bps = ((mid - vwap_fill) / mid) * 10000.0
            return vwap_fill, max(0.0, slippage_bps)

        # Fallback parametric market-impact model when no L2 book is available
        notional = quantity * ref_price
        slippage_bps = 2.0 + 0.5 * (notional / 50000.0)
        if side == "BUY":
            fill_price = ref_price * (1.0 + slippage_bps / 10000.0)
        else:
            fill_price = ref_price * (1.0 - slippage_bps / 10000.0)
        return fill_price, slippage_bps

    def open_position(
        self,
        symbol: str,
        side: PositionSide,
        quantity: float,
        ref_price: float,
        stop_loss: float,
        take_profit: float,
        config: BotConfig | None = None,
        orderbook: OrderBook | None = None,
        strategy_source: str = "meridian_ai_ensemble",
        entry_score: float = 0.0,
        rationale: str = "",
        agent_contributions: dict[str, float] | None = None,
        atr: float = 0.0,
        now: float | None = None,
        entry_regime: MarketRegime = "MEAN_REVERTING",
        entry_agent_votes: dict[str, float] | None = None,
        experiment_id: str | None = None,
        is_maker_fill: bool = False,
        maker_limit_price: float | None = None,
    ) -> TradeRecord | None:
        """Open a new LONG or SHORT position with exact account-currency collateral reservation and fee/slippage modeling."""
        cfg = config or self._default_config
        self._default_config = cfg

        if symbol in self.positions:
            return None
        if quantity <= 0.0 or ref_price <= 0.0:
            return None

        order_side: OrderSide = "BUY" if side == "LONG" else "SELL"
        if is_maker_fill and maker_limit_price is not None and maker_limit_price > 0.0:
            fill_price = float(maker_limit_price)
            slippage_bps = 0.0
            fee_bps = float(cfg.maker_fee_bps)
        else:
            fill_price, slippage_bps = self._simulate_fill(order_side, quantity, ref_price, orderbook)
            fee_bps = float(cfg.taker_fee_bps)

        fx = self._effective_fx()
        entry_notional_usd = fill_price * quantity
        entry_notional_acct = entry_notional_usd / fx
        fee_acct = entry_notional_acct * (fee_bps / 10000.0)

        required_cash = entry_notional_acct + fee_acct
        if required_cash > self.cash:
            return None

        # Reserve collateral + opening fee from account-currency cash
        self.cash -= required_cash

        ts = now if now is not None else time.time()
        # Initial mark price reflects current market mid/reference so NAV immediately reflects spread/slippage
        if orderbook is not None and orderbook.mid_price > 0.0:
            mark_price = orderbook.mid_price
        else:
            mark_price = ref_price

        sign = 1.0 if side == "LONG" else -1.0
        unrealized_pnl_acct = ((mark_price - fill_price) * quantity * sign) / fx
        unrealized_pnl_pct = (
            (unrealized_pnl_acct / entry_notional_acct * 100.0) if entry_notional_acct > 0.0 else 0.0
        )
        notional_value_acct = (mark_price * quantity) / fx

        votes_dict = dict(entry_agent_votes) if entry_agent_votes else {}
        pos = Position(
            symbol=symbol,
            side=side,
            quantity=quantity,
            entry_price=fill_price,
            current_price=mark_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            trailing_stop=stop_loss,
            unrealized_pnl=unrealized_pnl_acct,
            unrealized_pnl_pct=unrealized_pnl_pct,
            notional_value=notional_value_acct,
            opened_at=ts,
            strategy_source=strategy_source,
            fees_paid=fee_acct,
            entry_score=entry_score,
            highest_price=max(fill_price, mark_price),
            lowest_price=min(fill_price, mark_price),
            partial_tp_taken=False,
            entry_regime=entry_regime,
            entry_agent_votes=votes_dict,
        )
        self.positions[symbol] = pos
        self._position_fx[symbol] = fx

        contribs = dict(agent_contributions) if agent_contributions else {}
        self._entry_agent_contributions[symbol] = contribs
        if atr > 0.0:
            self._position_atr[symbol] = atr

        trade = TradeRecord(
            id=f"TRD-{uuid.uuid4().hex[:10].upper()}",
            symbol=symbol,
            side=side,
            action="OPEN",
            quantity=quantity,
            entry_price=fill_price,
            exit_price=None,
            fill_price=fill_price,
            slippage_bps=round(slippage_bps, 4),
            fee_usd=round(fee_acct, 6),
            realized_pnl=0.0,
            realized_pnl_pct=0.0,
            hold_seconds=0.0,
            timestamp=ts,
            rationale=rationale or f"Open {side} {symbol}",
            agent_contributions=contribs,
            fx_rate_used=round(self.eur_usd_rate, 6),
            experiment_id=experiment_id or self.active_experiment_id,
        )
        self.trades.append(trade)
        self.peak_nav = max(self.peak_nav, self.get_nav())
        return trade

    def _execute_partial_tp(
        self,
        symbol: str,
        ref_price: float,
        config: BotConfig,
        orderbook: OrderBook | None = None,
        now: float | None = None,
        close_fraction: float = 0.45,
        experiment_id: str | None = None,
    ) -> TradeRecord | None:
        """Close 45% of an open position at favorable trigger, book exact partial PnL,
        and lock stop_loss + trailing_stop to breakeven + fee buffer."""
        pos = self.positions.get(symbol)
        if pos is None or pos.partial_tp_taken or pos.quantity <= 0.0:
            return None

        frac = max(0.05, min(0.95, float(close_fraction)))
        close_qty = pos.quantity * frac
        remain_qty = pos.quantity - close_qty
        if close_qty <= 0.0 or remain_qty <= 0.0:
            return None

        fx = self._position_effective_fx(symbol)
        close_order_side: OrderSide = "SELL" if pos.side == "LONG" else "BUY"
        fill_price, slippage_bps = self._simulate_fill(close_order_side, close_qty, ref_price, orderbook)

        sign = 1.0 if pos.side == "LONG" else -1.0
        partial_entry_notional_acct = (pos.entry_price * close_qty) / fx
        partial_exit_notional_acct = (fill_price * close_qty) / fx
        close_fee_acct = partial_exit_notional_acct * (float(config.taker_fee_bps) / 10000.0)
        partial_gross_pnl_acct = ((fill_price - pos.entry_price) * close_qty * sign) / fx

        # Proportionally allocate opening fees so remaining position fees stay exact
        partial_open_fee_acct = pos.fees_paid * frac
        remain_open_fee_acct = pos.fees_paid - partial_open_fee_acct

        # Drift-free partial cash settlement
        self.cash += partial_entry_notional_acct + partial_gross_pnl_acct - close_fee_acct
        net_realized_pnl_acct = partial_gross_pnl_acct - partial_open_fee_acct - close_fee_acct
        net_realized_pnl_pct = (
            (net_realized_pnl_acct / partial_entry_notional_acct * 100.0)
            if partial_entry_notional_acct > 0.0
            else 0.0
        )

        # Reduce remaining position size, fees, and lock breakeven + fee buffer stops
        pos.quantity = remain_qty
        pos.fees_paid = remain_open_fee_acct
        pos.partial_tp_taken = True

        if pos.side == "LONG":
            be_stop = pos.entry_price * 1.0015
            pos.stop_loss = max(pos.stop_loss, be_stop)
            pos.trailing_stop = max(pos.trailing_stop, be_stop)
        else:
            be_stop = pos.entry_price * 0.9985
            pos.stop_loss = min(pos.stop_loss, be_stop) if pos.stop_loss > 0.0 else be_stop
            pos.trailing_stop = min(pos.trailing_stop, be_stop) if pos.trailing_stop > 0.0 else be_stop

        # Recompute remaining mark-to-market metrics
        mark = pos.current_price if pos.current_price > 0.0 else ref_price
        remain_entry_notional_acct = (pos.entry_price * pos.quantity) / fx
        pos.notional_value = (mark * pos.quantity) / fx
        pos.unrealized_pnl = ((mark - pos.entry_price) * pos.quantity * sign) / fx
        pos.unrealized_pnl_pct = (
            (pos.unrealized_pnl / remain_entry_notional_acct * 100.0)
            if remain_entry_notional_acct > 0.0
            else 0.0
        )

        ts = now if now is not None else time.time()
        hold_seconds = max(0.0, ts - pos.opened_at)
        entry_contribs = dict(self._entry_agent_contributions.get(symbol, {}))

        trade = TradeRecord(
            id=f"TRD-{uuid.uuid4().hex[:10].upper()}",
            symbol=symbol,
            side=pos.side,
            action="PARTIAL_TP",
            quantity=close_qty,
            entry_price=pos.entry_price,
            exit_price=fill_price,
            fill_price=fill_price,
            slippage_bps=round(slippage_bps, 4),
            fee_usd=round(close_fee_acct, 6),
            realized_pnl=round(net_realized_pnl_acct, 6),
            realized_pnl_pct=round(net_realized_pnl_pct, 4),
            hold_seconds=round(hold_seconds, 2),
            timestamp=ts,
            rationale=(
                f"Asymmetric partial TP ({int(round(frac * 100))}% closed @ {fill_price:.4f}, "
                f"stop locked to BE {be_stop:.4f})"
            ),
            agent_contributions=entry_contribs,
            fx_rate_used=round(fx if self.currency == "EUR" else self.eur_usd_rate, 6),
            experiment_id=experiment_id or self.active_experiment_id,
        )
        self.trades.append(trade)
        self.peak_nav = max(self.peak_nav, self.get_nav())
        return trade

    def close_position(
        self,
        symbol: str,
        ref_price: float,
        action: TradeAction = "CLOSE",
        config: BotConfig | None = None,
        orderbook: OrderBook | None = None,
        rationale: str = "",
        now: float | None = None,
        experiment_id: str | None = None,
    ) -> TradeRecord | None:
        """Close an existing position and settle exact collateral + PnL - closing fee back to cash."""
        pos = self.positions.get(symbol)
        if pos is None:
            return None

        cfg = config or self._default_config
        self._default_config = cfg

        effective_ref = (
            ref_price
            if ref_price > 0.0
            else (pos.current_price if pos.current_price > 0.0 else pos.entry_price)
        )
        close_order_side: OrderSide = "SELL" if pos.side == "LONG" else "BUY"
        fill_price, slippage_bps = self._simulate_fill(close_order_side, pos.quantity, effective_ref, orderbook)

        fx = self._position_effective_fx(symbol)
        entry_notional_acct = (pos.entry_price * pos.quantity) / fx
        exit_notional_acct = (fill_price * pos.quantity) / fx
        close_fee_acct = exit_notional_acct * (float(cfg.taker_fee_bps) / 10000.0)

        ts = now if now is not None else time.time()
        hold_seconds = max(0.0, ts - pos.opened_at)

        # Realistic US equity short-borrow fee (annualized APR prorated by exact hold time)
        borrow_fee_acct = 0.0
        is_equity = "-" not in symbol
        if pos.side == "SHORT" and is_equity and hold_seconds > 0.0:
            apr_pct = max(0.0, float(getattr(cfg, "equity_short_borrow_apr_pct", 1.5)))
            borrow_fee_acct = entry_notional_acct * (apr_pct / 100.0) * (hold_seconds / (365.0 * 86400.0))

        total_close_cost_acct = close_fee_acct + borrow_fee_acct

        sign = 1.0 if pos.side == "LONG" else -1.0
        gross_pnl_acct = ((fill_price - pos.entry_price) * pos.quantity * sign) / fx

        # Drift-free settlement: returns reserved entry_notional_acct + gross_pnl_acct - total_close_cost_acct
        self.cash += entry_notional_acct + gross_pnl_acct - total_close_cost_acct

        # Net roundtrip realized PnL includes opening fee, closing fee, and any equity short-borrow cost
        net_realized_pnl_acct = gross_pnl_acct - pos.fees_paid - total_close_cost_acct
        net_realized_pnl_pct = (
            (net_realized_pnl_acct / entry_notional_acct * 100.0) if entry_notional_acct > 0.0 else 0.0
        )

        entry_contribs = self._entry_agent_contributions.pop(symbol, {})
        self._position_atr.pop(symbol, None)
        self._position_fx.pop(symbol, None)
        del self.positions[symbol]

        self.cooldowns[symbol] = ts + float(cfg.cooldown_seconds)

        trade = TradeRecord(
            id=f"TRD-{uuid.uuid4().hex[:10].upper()}",
            symbol=symbol,
            side=pos.side,
            action=action,
            quantity=pos.quantity,
            entry_price=pos.entry_price,
            exit_price=fill_price,
            fill_price=fill_price,
            slippage_bps=round(slippage_bps, 4),
            fee_usd=round(total_close_cost_acct, 6),
            realized_pnl=round(net_realized_pnl_acct, 6),
            realized_pnl_pct=round(net_realized_pnl_pct, 4),
            hold_seconds=round(hold_seconds, 2),
            timestamp=ts,
            rationale=rationale or f"{action} {pos.side} {symbol}",
            agent_contributions=entry_contribs,
            fx_rate_used=round(fx if self.currency == "EUR" else self.eur_usd_rate, 6),
            experiment_id=experiment_id or self.active_experiment_id,
        )
        self.trades.append(trade)
        self.peak_nav = max(self.peak_nav, self.get_nav())
        return trade

    def update_marks_and_check_exits(
        self,
        ticks: dict[str, MarketTick],
        orderbooks: dict[str, OrderBook],
        signals: dict[str, CompositeSignal],
        config: BotConfig,
        now: float | None = None,
    ) -> list[TradeRecord]:
        """Update live mark prices, run asymmetric partial TP, ratchet trailing stops, and execute exits."""
        self._default_config = config
        ts = now if now is not None else time.time()
        closed_trades: list[TradeRecord] = []

        for symbol in list(self.positions.keys()):
            pos = self.positions[symbol]
            tick = ticks.get(symbol)
            ob = orderbooks.get(symbol)
            sig = signals.get(symbol)

            if tick is not None and tick.price > 0.0:
                mark_price = tick.price
            elif ob is not None and ob.mid_price > 0.0:
                mark_price = ob.mid_price
            else:
                mark_price = pos.current_price if pos.current_price > 0.0 else pos.entry_price

            fx = self._position_effective_fx(symbol)
            sign = 1.0 if pos.side == "LONG" else -1.0

            # Update mark-to-market metrics (prices in USD, balances in account currency)
            pos.current_price = mark_price
            pos.notional_value = (mark_price * pos.quantity) / fx
            pos.unrealized_pnl = ((mark_price - pos.entry_price) * pos.quantity * sign) / fx

            entry_notional_acct = (pos.entry_price * pos.quantity) / fx
            pos.unrealized_pnl_pct = (
                (pos.unrealized_pnl / entry_notional_acct) * 100.0 if entry_notional_acct > 0.0 else 0.0
            )
            pos.highest_price = max(pos.highest_price or pos.entry_price, mark_price)
            pos.lowest_price = min(pos.lowest_price or pos.entry_price, mark_price)

            # Resolve ATR for partial TP & trailing stop ratcheting
            atr = 0.0
            if sig is not None and sig.atr > 0.0:
                atr = sig.atr
                self._position_atr[symbol] = atr
            elif symbol in self._position_atr and self._position_atr[symbol] > 0.0:
                atr = self._position_atr[symbol]
            elif pos.stop_loss > 0.0:
                atr = abs(pos.entry_price - pos.stop_loss) / max(float(config.atr_stop_multiplier), 0.5)

            # Check if full take-profit is already reached before considering partial TP
            hit_full_tp = (
                (pos.side == "LONG" and pos.take_profit > 0.0 and mark_price >= pos.take_profit)
                or (pos.side == "SHORT" and pos.take_profit > 0.0 and mark_price <= pos.take_profit)
            )

            # Asymmetric Partial Take-Profit (45% scale-out + breakeven stop lock)
            if not hit_full_tp and config.partial_tp_enabled and not pos.partial_tp_taken:
                favorable_move = (
                    (mark_price - pos.entry_price)
                    if pos.side == "LONG"
                    else (pos.entry_price - mark_price)
                )
                tp_dist = abs(pos.take_profit - pos.entry_price) if pos.take_profit > 0.0 else 0.0
                ptp_atr = (
                    sig.atr
                    if (sig is not None and sig.atr > 0.0)
                    else (
                        self._position_atr[symbol]
                        if (symbol in self._position_atr and self._position_atr[symbol] > 0.0)
                        else (tp_dist / 3.0)
                    )
                )
                trigger_distance = max(1.6 * ptp_atr, tp_dist * 0.48)
                if trigger_distance > 0.0 and favorable_move >= trigger_distance:
                    partial_trade = self._execute_partial_tp(
                        symbol=symbol,
                        ref_price=mark_price,
                        config=config,
                        orderbook=ob,
                        now=ts,
                    )
                    if partial_trade is not None:
                        closed_trades.append(partial_trade)

            if atr > 0.0:
                trail_distance = max(
                    atr * max(1.0, float(config.atr_stop_multiplier) * 0.65),
                    pos.entry_price * 0.0035,
                )
                if pos.side == "LONG":
                    if pos.highest_price >= pos.entry_price + 0.6 * atr:
                        candidate_trail = pos.highest_price - trail_distance
                        if candidate_trail > pos.trailing_stop:
                            pos.trailing_stop = candidate_trail
                else:
                    if pos.lowest_price <= pos.entry_price - 0.6 * atr:
                        candidate_trail = pos.lowest_price + trail_distance
                        if pos.trailing_stop <= 0.0 or candidate_trail < pos.trailing_stop:
                            pos.trailing_stop = candidate_trail

            # Evaluate full exit triggers
            exit_action: TradeAction | None = None
            exit_reason = ""
            signal_exit_cutoff = float(config.entry_threshold) * 1.15

            if pos.side == "LONG":
                if pos.take_profit > 0.0 and mark_price >= pos.take_profit:
                    exit_action = "TAKE_PROFIT"
                    exit_reason = f"Take profit reached ({mark_price:.4f} >= {pos.take_profit:.4f})"
                elif pos.stop_loss > 0.0 and mark_price <= pos.stop_loss:
                    exit_action = "STOP_LOSS"
                    exit_reason = f"Stop loss triggered ({mark_price:.4f} <= {pos.stop_loss:.4f})"
                elif pos.trailing_stop > 0.0 and mark_price <= pos.trailing_stop:
                    exit_action = "TRAILING_STOP"
                    exit_reason = f"Trailing stop triggered ({mark_price:.4f} <= {pos.trailing_stop:.4f})"
                elif sig is not None and sig.composite_score <= -signal_exit_cutoff:
                    exit_action = "SIGNAL_EXIT"
                    exit_reason = (
                        f"Opposite alpha signal ({sig.composite_score:+.1f} <= -{signal_exit_cutoff:.1f})"
                    )
            else:  # SHORT
                if pos.take_profit > 0.0 and mark_price <= pos.take_profit:
                    exit_action = "TAKE_PROFIT"
                    exit_reason = f"Take profit reached ({mark_price:.4f} <= {pos.take_profit:.4f})"
                elif pos.stop_loss > 0.0 and mark_price >= pos.stop_loss:
                    exit_action = "STOP_LOSS"
                    exit_reason = f"Stop loss triggered ({mark_price:.4f} >= {pos.stop_loss:.4f})"
                elif pos.trailing_stop > 0.0 and mark_price >= pos.trailing_stop:
                    exit_action = "TRAILING_STOP"
                    exit_reason = f"Trailing stop triggered ({mark_price:.4f} >= {pos.trailing_stop:.4f})"
                elif sig is not None and sig.composite_score >= signal_exit_cutoff:
                    exit_action = "SIGNAL_EXIT"
                    exit_reason = (
                        f"Opposite alpha signal ({sig.composite_score:+.1f} >= +{signal_exit_cutoff:.1f})"
                    )

            if exit_action is not None:
                trade = self.close_position(
                    symbol=symbol,
                    ref_price=mark_price,
                    action=exit_action,
                    config=config,
                    orderbook=ob,
                    rationale=exit_reason,
                    now=ts,
                )
                if trade is not None:
                    closed_trades.append(trade)

        self.peak_nav = max(self.peak_nav, self.get_nav())
        return closed_trades

    def flatten_all(
        self,
        ticks: dict[str, MarketTick],
        orderbooks: dict[str, OrderBook],
        action: TradeAction = "KILL_SWITCH",
        config: BotConfig | None = None,
        now: float | None = None,
    ) -> list[TradeRecord]:
        """Immediately liquidate all open positions at current market / orderbook liquidity."""
        cfg = config or self._default_config
        ts = now if now is not None else time.time()
        closed: list[TradeRecord] = []

        for symbol in list(self.positions.keys()):
            pos = self.positions[symbol]
            tick = ticks.get(symbol)
            ob = orderbooks.get(symbol)
            ref_price = (
                tick.price
                if (tick is not None and tick.price > 0.0)
                else (ob.mid_price if (ob is not None and ob.mid_price > 0.0) else pos.current_price)
            )
            trade = self.close_position(
                symbol=symbol,
                ref_price=ref_price,
                action=action,
                config=cfg,
                orderbook=ob,
                rationale=f"Flattened via {action}",
                now=ts,
            )
            if trade is not None:
                closed.append(trade)

        return closed

    def record_equity_point(self, now: float | None = None) -> EquityPoint:
        """Append and return a snapshot point on the portfolio equity curve."""
        ts = now if now is not None else time.time()
        nav = self.get_nav()
        self.peak_nav = max(self.peak_nav, nav)
        dd_pct = ((self.peak_nav - nav) / self.peak_nav * 100.0) if self.peak_nav > 0.0 else 0.0
        pt = EquityPoint(
            timestamp=ts,
            nav=round(nav, 4),
            cash=round(self.cash, 4),
            unrealized_pnl=round(self.get_unrealized_pnl(), 4),
            realized_pnl=round(self.get_realized_pnl(), 4),
            drawdown_pct=round(max(0.0, dd_pct), 4),
        )
        self.equity_curve.append(pt)
        if len(self.equity_curve) > 500:
            self.equity_curve = self.equity_curve[-500:]
        return pt

    def _compute_annualized_sharpe(self) -> float:
        """Compute annualized Sharpe ratio from equity curve returns (clamped to finite bounds)."""
        if len(self.equity_curve) < 3:
            return 0.0

        returns: list[float] = []
        deltas_s: list[float] = []
        for i in range(1, len(self.equity_curve)):
            prev = self.equity_curve[i - 1]
            curr = self.equity_curve[i]
            if prev.nav > 0.0:
                returns.append((curr.nav - prev.nav) / prev.nav)
                dt = curr.timestamp - prev.timestamp
                if dt > 0.0:
                    deltas_s.append(dt)

        if len(returns) < 2:
            return 0.0

        n = len(returns)
        mean_r = sum(returns) / n
        var_r = sum((r - mean_r) ** 2 for r in returns) / (n - 1)
        std_r = math.sqrt(var_r) if var_r > 0.0 else 0.0
        if std_r <= 1e-12:
            return 0.0

        avg_dt_s = (sum(deltas_s) / len(deltas_s)) if deltas_s else 15.0
        periods_per_year = (365.25 * 86400.0) / max(avg_dt_s, 1.0)
        sharpe = (mean_r / std_r) * math.sqrt(periods_per_year)
        if not math.isfinite(sharpe):
            return 0.0
        return max(-25.0, min(25.0, sharpe))

    def get_metrics(self) -> PerformanceMetrics:
        """Aggregate exact portfolio valuation and trade performance metrics."""
        nav = self.get_nav()
        unrealized_pnl = self.get_unrealized_pnl()
        closed_trades = [t for t in self.trades if t.action != "OPEN"]
        realized_pnl = sum(t.realized_pnl for t in closed_trades)
        total_pnl = nav - self.initial_capital
        total_return_pct = (
            (total_pnl / self.initial_capital) * 100.0 if self.initial_capital > 0.0 else 0.0
        )
        total_fees_usd = sum(t.fee_usd for t in self.trades)

        winning = [t for t in closed_trades if t.realized_pnl > 0.0]
        losing = [t for t in closed_trades if t.realized_pnl <= 0.0]
        win_count = len(winning)
        loss_count = len(losing)
        closed_count = len(closed_trades)

        win_rate_pct = (win_count / closed_count * 100.0) if closed_count > 0 else 0.0
        gross_profit = sum(t.realized_pnl for t in winning)
        gross_loss = abs(sum(t.realized_pnl for t in losing))

        if gross_loss > 1e-12:
            profit_factor = min(99.99, gross_profit / gross_loss)
        elif gross_profit > 0.0:
            profit_factor = 99.99
        else:
            profit_factor = 0.0

        avg_win_usd = (gross_profit / win_count) if win_count > 0 else 0.0
        avg_loss_usd = (sum(t.realized_pnl for t in losing) / loss_count) if loss_count > 0 else 0.0
        expectancy_usd = (realized_pnl / closed_count) if closed_count > 0 else 0.0

        return PerformanceMetrics(
            currency=self.currency,
            eur_usd_rate=round(self.eur_usd_rate, 6),
            nav=round(nav, 4),
            cash=round(self.cash, 4),
            initial_capital=round(self.initial_capital, 4),
            total_pnl=round(total_pnl, 4),
            total_return_pct=round(total_return_pct, 4),
            realized_pnl=round(realized_pnl, 4),
            unrealized_pnl=round(unrealized_pnl, 4),
            total_fees_usd=round(total_fees_usd, 4),
            total_trades=len(self.trades),
            closed_trades=closed_count,
            winning_trades=win_count,
            losing_trades=loss_count,
            win_rate_pct=round(win_rate_pct, 2),
            profit_factor=round(profit_factor, 2),
            sharpe_ratio=round(self._compute_annualized_sharpe(), 2),
            max_drawdown_pct=round(self.get_max_drawdown_pct(), 4),
            avg_win_usd=round(avg_win_usd, 4),
            avg_loss_usd=round(avg_loss_usd, 4),
            expectancy_usd=round(expectancy_usd, 4),
        )

    def get_agent_stats(
        self,
        signals: dict[str, CompositeSignal] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Compute per-agent performance attribution across closed trades and live signal votes."""
        display_names = dict(AGENT_DISPLAY_NAMES)
        abs_scores: dict[str, list[float]] = {k: [] for k in DEFAULT_STRATEGY_WEIGHTS}
        trades_led: dict[str, int] = {k: 0 for k in DEFAULT_STRATEGY_WEIGHTS}
        wins_led: dict[str, int] = {k: 0 for k in DEFAULT_STRATEGY_WEIGHTS}
        pnl_led: dict[str, float] = {k: 0.0 for k in DEFAULT_STRATEGY_WEIGHTS}

        if signals:
            for sig in signals.values():
                for vote in sig.agents:
                    name = vote.agent_name
                    display_names[name] = vote.display_name or display_names.get(name, name)
                    abs_scores.setdefault(name, []).append(abs(vote.score))
                    trades_led.setdefault(name, 0)
                    wins_led.setdefault(name, 0)
                    pnl_led.setdefault(name, 0.0)

        for trade in self.trades:
            if trade.action == "OPEN" or not trade.agent_contributions:
                continue
            # Identify the leading agent aligned with trade direction (fallback to largest abs)
            direction = 1.0 if trade.side == "LONG" else -1.0
            aligned = {
                k: v * direction
                for k, v in trade.agent_contributions.items()
                if v * direction > 0.0
            }
            if aligned:
                leader = max(aligned.items(), key=lambda kv: kv[1])[0]
            else:
                leader = max(trade.agent_contributions.items(), key=lambda kv: abs(kv[1]))[0]

            trades_led[leader] = trades_led.get(leader, 0) + 1
            pnl_led[leader] = pnl_led.get(leader, 0.0) + trade.realized_pnl
            if trade.realized_pnl > 0.0:
                wins_led[leader] = wins_led.get(leader, 0) + 1

        stats: dict[str, dict[str, Any]] = {}
        for agent_name in display_names:
            scores = abs_scores.get(agent_name, [])
            avg_abs = (sum(scores) / len(scores)) if scores else 0.0
            led = trades_led.get(agent_name, 0)
            wins = wins_led.get(agent_name, 0)
            wr = (wins / led * 100.0) if led > 0 else 0.0
            stats[agent_name] = {
                "display_name": display_names[agent_name],
                "avg_abs_score": round(avg_abs, 3),
                "trades_led": led,
                "win_rate_pct": round(wr, 1),
                "total_pnl_led": round(pnl_led.get(agent_name, 0.0), 2),
            }

        return stats
