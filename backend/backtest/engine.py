"""Institutional Zero-Lookahead Walk-Forward Backtester for Meridian v2.0 All-Seeing Eye.

Guarantees:
1. Strict zero-lookahead: at bar ``i``, only ``candles[max(0, i-160):i+1]`` (plus
   incrementally resampled strictly causal 3x and 12x HTF bars using ONLY bars
   ``<= i`` and timestamp-aligned ``btc_candles`` with ``ts <= candles[i].timestamp``)
   are passed to ``AlphaEnsemble.evaluate(...)``.
2. Online Bayesian Quant AI Brain: runs a fresh ``MeridianAIBrain`` per backtest,
   gating entries on ``signal.ai_verdict == "APPROVE"`` (MTF confluence + net EV edge)
   and updating per-agent/per-regime posteriors after every closed trade.
3. Asymmetric Partial Take-Profit: when favorable excursion reaches
   ``max(1.6 * atr, 0.48 * tp_dist)``, banks 45% of position at market and shifts
   the remaining 55% runner's stop-loss to breakeven + fee buffer
   ``entry * (1 ± 0.0015)``, letting the runner trail to full TP.
4. Conservative intrabar execution: stop-loss / trailing-stop levels are checked
   BEFORE take-profit / partial-TP when both fall within the same bar's ``[low, high]``.
5. Realistic transaction costs: 3 bps adverse spread/slippage + ``req.fee_bps``
   exchange fee on both entry and exit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from backend.ai.adaptive_brain import MeridianAIBrain
from backend.config import SYMBOL_MAP
from backend.models import (
    BacktestRequest,
    BacktestResult,
    BotConfig,
    Candle,
    MarketRegime,
    PositionSide,
    Timeframe,
)
from backend.strategies.ensemble import AlphaEnsemble

WARMUP_BARS: int = 60
LOOKBACK_WINDOW: int = 160
SLIPPAGE_BPS: float = 3.0
MAX_EQUITY_CURVE_POINTS: int = 150
PARTIAL_TP_FRACTION: float = 0.45
BREAKEVEN_FEE_BUFFER: float = 0.0015

_ALL_REGIMES: tuple[MarketRegime, ...] = (
    "TRENDING_UP",
    "TRENDING_DOWN",
    "MEAN_REVERTING",
    "HIGH_VOLATILITY",
)

_BARS_PER_YEAR_CRYPTO: dict[Timeframe, float] = {
    "1m": 365.0 * 24.0 * 60.0,
    "5m": 365.0 * 24.0 * 12.0,
    "15m": 365.0 * 24.0 * 4.0,
    "1h": 365.0 * 24.0,
}

_BARS_PER_YEAR_EQUITY: dict[Timeframe, float] = {
    "1m": 252.0 * 390.0,
    "5m": 252.0 * 78.0,
    "15m": 252.0 * 26.0,
    "1h": 252.0 * 6.5,
}


class _CausalResampler:
    """Strictly causal O(1)-per-bar higher-timeframe candle aggregator.

    Aggregates consecutive buckets of ``factor`` base bars strictly up to the
    current bar ``i`` so no future bar ``> i`` is ever observed.
    """

    __slots__ = ("factor", "_completed", "_current", "_count")

    def __init__(self, factor: int) -> None:
        self.factor = max(1, int(factor))
        self._completed: list[Candle] = []
        self._current: Candle | None = None
        self._count: int = 0

    def push(self, bar: Candle) -> None:
        if self._current is None or self._count >= self.factor:
            if self._current is not None:
                self._completed.append(self._current)
            self._current = Candle(
                timestamp=bar.timestamp,
                open=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
            )
            self._count = 1
        else:
            cur = self._current
            self._current = Candle(
                timestamp=cur.timestamp,
                open=cur.open,
                high=bar.high if bar.high > cur.high else cur.high,
                low=bar.low if bar.low < cur.low else cur.low,
                close=bar.close,
                volume=cur.volume + bar.volume,
            )
            self._count += 1

    def get_window(self, max_bars: int = 80) -> list[Candle]:
        if self._current is None:
            return []
        if max_bars <= 1:
            return [self._current]
        tail = self._completed[-(max_bars - 1) :]
        return [*tail, self._current]


@dataclass
class _OpenPos:
    side: PositionSide
    quantity: float
    initial_quantity: float
    entry_price: float
    entry_time: int
    entry_fee: float
    stop_loss: float
    take_profit: float
    trailing_stop: float
    entry_atr: float
    tp_dist: float
    highest_price: float
    lowest_price: float
    regime: MarketRegime
    entry_score: float
    partial_tp_taken: bool = False
    realized_partial_pnl: float = 0.0
    entry_agent_votes: dict[str, float] = field(default_factory=dict)


class BacktestEngine:
    """Walk-forward zero-lookahead strategy backtesting engine with online Bayesian AI."""

    def __init__(self, ensemble: AlphaEnsemble | None = None) -> None:
        self.ensemble = ensemble if ensemble is not None else AlphaEnsemble()

    def run(
        self,
        req: BacktestRequest,
        candles: list[Candle],
        btc_candles: list[Candle] | None = None,
    ) -> BacktestResult:
        """Execute a strictly causal walk-forward backtest over ``candles``."""
        n = len(candles)
        init_cap = max(1.0, float(req.initial_capital))

        if n <= WARMUP_BARS:
            start_ts = int(candles[0].timestamp) if n > 0 else 0
            end_ts = int(candles[-1].timestamp) if n > 0 else 0
            bnh = (
                ((candles[-1].close / candles[0].close) - 1.0) * 100.0
                if (n >= 2 and candles[0].close > 0.0)
                else 0.0
            )
            return BacktestResult(
                symbol=req.symbol,
                timeframe=req.timeframe,
                bars_tested=0,
                start_time=start_ts,
                end_time=end_ts,
                initial_capital=round(init_cap, 2),
                final_nav=round(init_cap, 2),
                total_return_pct=0.0,
                buy_and_hold_pct=round(bnh, 3),
                alpha_pct=round(-bnh, 3),
                sharpe_ratio=0.0,
                sortino_ratio=0.0,
                calmar_ratio=0.0,
                max_drawdown_pct=0.0,
                win_rate_pct=0.0,
                profit_factor=0.0,
                expectancy_usd=0.0,
                total_trades=0,
                total_fees_usd=0.0,
                equity_curve=[],
                trades=[],
                regime_breakdown={
                    r: {"trades": 0, "wins": 0, "win_rate_pct": 0.0, "net_pnl": 0.0, "bars": 0}
                    for r in _ALL_REGIMES
                },
            )

        cfg = BotConfig(
            initial_capital=init_cap,
            entry_threshold=float(req.entry_threshold),
            exit_threshold=max(10.0, float(req.entry_threshold) * 0.5),
            risk_per_trade_pct=float(req.risk_per_trade_pct),
            taker_fee_bps=float(req.fee_bps),
            allow_shorting=bool(req.allow_shorting),
        )

        # Fresh online Bayesian AI Brain per backtest (100% deterministic & causal)
        ai_brain = MeridianAIBrain()

        # Strictly causal 3x and 12x HTF resamplers warmed ONLY on bars < WARMUP_BARS
        resampler_3x = _CausalResampler(factor=3)
        resampler_12x = _CausalResampler(factor=12)
        for j in range(WARMUP_BARS):
            resampler_3x.push(candles[j])
            resampler_12x.push(candles[j])

        slip_rate = SLIPPAGE_BPS * 1e-4
        fee_rate = max(0.0, float(req.fee_bps)) * 1e-4
        max_pos_fraction = min(0.35, max(0.10, cfg.max_position_pct / 100.0))

        equity_closed = init_cap
        peak_nav = init_cap
        max_dd_pct = 0.0
        total_fees = 0.0

        pos: _OpenPos | None = None
        trades: list[dict[str, Any]] = []
        raw_equity_curve: list[dict[str, Any]] = []
        nav_series: list[float] = []

        regime_bars: dict[MarketRegime, int] = {r: 0 for r in _ALL_REGIMES}
        regime_trades: dict[MarketRegime, list[float]] = {r: [] for r in _ALL_REGIMES}

        bench_start_price = max(float(candles[WARMUP_BARS].close), 1e-12)
        btc_ptr = 0
        btc_len = len(btc_candles) if btc_candles is not None else 0

        def _take_partial_tp(raw_exit_price: float, exit_time: int) -> None:
            nonlocal equity_closed, total_fees, pos
            if pos is None or pos.partial_tp_taken:
                return

            bank_qty = pos.quantity * PARTIAL_TP_FRACTION
            rem_qty = pos.quantity - bank_qty
            if bank_qty <= 1e-12 or rem_qty <= 1e-12:
                return

            if pos.side == "LONG":
                fill_exit = raw_exit_price * (1.0 - slip_rate)
                gross_pnl = (fill_exit - pos.entry_price) * bank_qty
            else:
                fill_exit = raw_exit_price * (1.0 + slip_rate)
                gross_pnl = (pos.entry_price - fill_exit) * bank_qty

            part_entry_fee = pos.entry_fee * PARTIAL_TP_FRACTION
            pos.entry_fee -= part_entry_fee
            exit_fee = abs(fill_exit * bank_qty) * fee_rate
            total_fees += exit_fee

            net_pnl = gross_pnl - part_entry_fee - exit_fee
            part_notional = max(pos.entry_price * bank_qty, 1e-8)
            pnl_pct = (net_pnl / part_notional) * 100.0

            equity_closed += net_pnl
            regime_trades[pos.regime].append(net_pnl)

            trades.append(
                {
                    "id": f"bt-{len(trades) + 1}",
                    "symbol": req.symbol,
                    "side": pos.side,
                    "entry_time": pos.entry_time,
                    "exit_time": exit_time,
                    "entry_price": round(pos.entry_price, 6),
                    "exit_price": round(fill_exit, 6),
                    "quantity": round(bank_qty, 6),
                    "realized_pnl": round(net_pnl, 2),
                    "realized_pnl_pct": round(pnl_pct, 3),
                    "fee_usd": round(part_entry_fee + exit_fee, 4),
                    "exit_reason": "PARTIAL_TP",
                    "regime": pos.regime,
                    "entry_score": round(pos.entry_score, 2),
                }
            )

            pos.quantity = rem_qty
            pos.partial_tp_taken = True
            pos.realized_partial_pnl += net_pnl

            # Shift remaining 55% runner stop-loss to breakeven + fee buffer
            if pos.side == "LONG":
                be_stop = pos.entry_price * (1.0 + BREAKEVEN_FEE_BUFFER)
                pos.stop_loss = max(pos.stop_loss, be_stop)
                pos.trailing_stop = max(pos.trailing_stop, be_stop)
            else:
                be_stop = pos.entry_price * (1.0 - BREAKEVEN_FEE_BUFFER)
                pos.stop_loss = min(pos.stop_loss, be_stop)
                pos.trailing_stop = min(pos.trailing_stop, be_stop)

        def _close_position(raw_exit_price: float, exit_time: int, exit_reason: str) -> None:
            nonlocal equity_closed, total_fees, pos
            if pos is None:
                return
            if pos.side == "LONG":
                fill_exit = raw_exit_price * (1.0 - slip_rate)
                gross_pnl = (fill_exit - pos.entry_price) * pos.quantity
            else:
                fill_exit = raw_exit_price * (1.0 + slip_rate)
                gross_pnl = (pos.entry_price - fill_exit) * pos.quantity

            exit_fee = abs(fill_exit * pos.quantity) * fee_rate
            total_fees += exit_fee
            net_pnl = gross_pnl - pos.entry_fee - exit_fee
            leg_notional = max(pos.entry_price * pos.quantity, 1e-8)
            pnl_pct = (net_pnl / leg_notional) * 100.0

            equity_closed += net_pnl
            regime_trades[pos.regime].append(net_pnl)

            trades.append(
                {
                    "id": f"bt-{len(trades) + 1}",
                    "symbol": req.symbol,
                    "side": pos.side,
                    "entry_time": pos.entry_time,
                    "exit_time": exit_time,
                    "entry_price": round(pos.entry_price, 6),
                    "exit_price": round(fill_exit, 6),
                    "quantity": round(pos.quantity, 6),
                    "realized_pnl": round(net_pnl, 2),
                    "realized_pnl_pct": round(pnl_pct, 3),
                    "fee_usd": round(pos.entry_fee + exit_fee, 4),
                    "exit_reason": exit_reason,
                    "regime": pos.regime,
                    "entry_score": round(pos.entry_score, 2),
                }
            )

            # Online Bayesian learning update once per full trade lifecycle
            initial_notional = max(pos.entry_price * pos.initial_quantity, 1e-8)
            combined_pnl_pct = ((pos.realized_partial_pnl + net_pnl) / initial_notional) * 100.0
            ai_brain.record_trade_outcome(
                regime=pos.regime,
                agent_votes=pos.entry_agent_votes,
                side=pos.side,
                realized_pnl_pct=combined_pnl_pct,
            )

            pos = None

        for i in range(WARMUP_BARS, n):
            bar = candles[i]
            is_last_bar = i == n - 1

            # Push bar i into strictly causal HTF resamplers (ONLY bars <= i)
            resampler_3x.push(bar)
            resampler_12x.push(bar)

            # 1. Intrabar exit checks on existing position (using levels set strictly prior to bar i)
            if pos is not None:
                if pos.side == "LONG":
                    eff_stop = max(pos.stop_loss, pos.trailing_stop)
                    stop_label = "TRAILING_STOP" if pos.trailing_stop > pos.stop_loss else "STOP_LOSS"
                    # Conservative priority: if both stop and TP touched in same bar, assume stop triggers first
                    if bar.low <= eff_stop:
                        trigger_px = min(float(bar.open), eff_stop)
                        _close_position(trigger_px, int(bar.timestamp), stop_label)
                    elif bar.high >= pos.take_profit:
                        trigger_px = max(float(bar.open), pos.take_profit)
                        _close_position(trigger_px, int(bar.timestamp), "TAKE_PROFIT")
                    else:
                        # Asymmetric Partial Take-Profit check
                        if cfg.partial_tp_enabled and not pos.partial_tp_taken:
                            partial_dist = max(1.6 * pos.entry_atr, 0.48 * pos.tp_dist)
                            partial_target = pos.entry_price + partial_dist
                            if partial_target < pos.take_profit and bar.high >= partial_target:
                                trigger_px = max(float(bar.open), partial_target)
                                _take_partial_tp(trigger_px, int(bar.timestamp))

                        # Update trailing stop after surviving bar
                        if pos is not None:
                            if bar.high > pos.highest_price:
                                pos.highest_price = float(bar.high)
                            trail_activation = max(pos.entry_atr * 1.0, pos.entry_price * 0.003)
                            if pos.highest_price - pos.entry_price >= trail_activation:
                                trail_dist = max(pos.entry_atr * cfg.atr_stop_multiplier, pos.highest_price * 0.004)
                                pos.trailing_stop = max(pos.trailing_stop, pos.highest_price - trail_dist)
                else:
                    eff_stop = min(pos.stop_loss, pos.trailing_stop)
                    stop_label = "TRAILING_STOP" if pos.trailing_stop < pos.stop_loss else "STOP_LOSS"
                    if bar.high >= eff_stop:
                        trigger_px = max(float(bar.open), eff_stop)
                        _close_position(trigger_px, int(bar.timestamp), stop_label)
                    elif bar.low <= pos.take_profit:
                        trigger_px = min(float(bar.open), pos.take_profit)
                        _close_position(trigger_px, int(bar.timestamp), "TAKE_PROFIT")
                    else:
                        # Asymmetric Partial Take-Profit check
                        if cfg.partial_tp_enabled and not pos.partial_tp_taken:
                            partial_dist = max(1.6 * pos.entry_atr, 0.48 * pos.tp_dist)
                            partial_target = pos.entry_price - partial_dist
                            if partial_target > pos.take_profit and bar.low <= partial_target:
                                trigger_px = min(float(bar.open), partial_target)
                                _take_partial_tp(trigger_px, int(bar.timestamp))

                        if pos is not None:
                            if bar.low < pos.lowest_price:
                                pos.lowest_price = float(bar.low)
                            trail_activation = max(pos.entry_atr * 1.0, pos.entry_price * 0.003)
                            if pos.entry_price - pos.lowest_price >= trail_activation:
                                trail_dist = max(pos.entry_atr * cfg.atr_stop_multiplier, pos.lowest_price * 0.004)
                                pos.trailing_stop = min(pos.trailing_stop, pos.lowest_price + trail_dist)

            # 2. Strictly zero-lookahead window slice + causal 3x & 12x HTF bars for bar i
            window = candles[max(0, i - LOOKBACK_WINDOW) : i + 1]
            htf_3x = resampler_3x.get_window(80)
            htf_12x = resampler_12x.get_window(80)

            btc_window: list[Candle] | None = None
            if btc_candles is not None and btc_len > 0:
                while btc_ptr < btc_len and btc_candles[btc_ptr].timestamp <= bar.timestamp:
                    btc_ptr += 1
                if btc_ptr > 0:
                    btc_window = btc_candles[max(0, btc_ptr - (LOOKBACK_WINDOW + 1)) : btc_ptr]

            signal = self.ensemble.evaluate(
                symbol=req.symbol,
                candles=window,
                tick=None,
                orderbook=None,
                sentiment=None,
                btc_candles=btc_window,
                config=cfg,
                candles_15m=htf_3x,
                candles_1h=htf_12x,
                macro_context=None,
                ai_brain=ai_brain,
                record_ai_stats=False,
            )
            regime_bars[signal.regime] = regime_bars.get(signal.regime, 0) + 1

            # 3. Signal reversal exit
            exit_thresh = max(12.0, float(req.entry_threshold) * 0.55)
            if pos is not None:
                if pos.side == "LONG" and signal.composite_score <= -exit_thresh:
                    _close_position(float(bar.close), int(bar.timestamp), "SIGNAL_EXIT")
                elif pos.side == "SHORT" and signal.composite_score >= exit_thresh:
                    _close_position(float(bar.close), int(bar.timestamp), "SIGNAL_EXIT")

            # 4. New entry on bar close — gated strictly on AI Brain APPROVE (never open on final bar)
            if pos is None and not is_last_bar and equity_closed > 0.0 and signal.ai_verdict == "APPROVE":
                desired_side: PositionSide | None = None
                if signal.action in ("BUY", "STRONG_BUY"):
                    desired_side = "LONG"
                elif req.allow_shorting and signal.action in ("SELL", "STRONG_SELL"):
                    desired_side = "SHORT"

                if desired_side is not None:
                    raw_px = float(bar.close)
                    fill_px = raw_px * (1.0 + slip_rate) if desired_side == "LONG" else raw_px * (1.0 - slip_rate)
                    stop_dist = max(abs(signal.target_entry - signal.stop_loss), fill_px * 0.0035)
                    tp_dist = max(abs(signal.take_profit - signal.target_entry), fill_px * 0.0070)

                    risk_usd = equity_closed * (float(req.risk_per_trade_pct) / 100.0)
                    qty_risk = risk_usd / stop_dist
                    max_notional = equity_closed * max_pos_fraction
                    notional = min(qty_risk * fill_px, max_notional)

                    if notional > 1.0 and fill_px > 0.0:
                        qty = notional / fill_px
                        entry_fee = notional * fee_rate
                        total_fees += entry_fee

                        if desired_side == "LONG":
                            sl = max(fill_px * 0.05, fill_px - stop_dist)
                            tp = fill_px + tp_dist
                        else:
                            sl = fill_px + stop_dist
                            tp = max(fill_px * 0.05, fill_px - tp_dist)

                        pos = _OpenPos(
                            side=desired_side,
                            quantity=qty,
                            initial_quantity=qty,
                            entry_price=fill_px,
                            entry_time=int(bar.timestamp),
                            entry_fee=entry_fee,
                            stop_loss=sl,
                            take_profit=tp,
                            trailing_stop=sl,
                            entry_atr=max(signal.atr, fill_px * 0.002),
                            tp_dist=tp_dist,
                            highest_price=fill_px,
                            lowest_price=fill_px,
                            regime=signal.regime,
                            entry_score=signal.composite_score,
                            partial_tp_taken=False,
                            realized_partial_pnl=0.0,
                            entry_agent_votes={a.agent_name: float(a.score) for a in signal.agents},
                        )

            # 5. Close any remaining position at end of test window for clean PnL reconciliation
            if is_last_bar and pos is not None:
                _close_position(float(bar.close), int(bar.timestamp), "END_OF_BACKTEST")

            # 6. Mark-to-market NAV & Drawdown
            if pos is not None:
                if pos.side == "LONG":
                    unrealized = (float(bar.close) - pos.entry_price) * pos.quantity
                else:
                    unrealized = (pos.entry_price - float(bar.close)) * pos.quantity
                nav = equity_closed - pos.entry_fee + unrealized
            else:
                nav = equity_closed

            nav = max(0.0, nav)
            if nav > peak_nav:
                peak_nav = nav
            dd_pct = ((peak_nav - nav) / peak_nav * 100.0) if peak_nav > 1e-8 else 0.0
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct

            bench_nav = init_cap * (float(bar.close) / bench_start_price)
            nav_series.append(nav)
            raw_equity_curve.append(
                {
                    "timestamp": int(bar.timestamp),
                    "nav": round(nav, 2),
                    "benchmark_nav": round(bench_nav, 2),
                    "drawdown_pct": round(dd_pct, 4),
                }
            )

        # Institutional Tear-Sheet Metrics
        final_nav = nav_series[-1] if nav_series else init_cap
        total_return_pct = ((final_nav / init_cap) - 1.0) * 100.0
        buy_and_hold_pct = ((float(candles[-1].close) / bench_start_price) - 1.0) * 100.0
        alpha_pct = total_return_pct - buy_and_hold_pct

        spec = SYMBOL_MAP.get(req.symbol)
        is_equity = (
            spec.asset_class == "equity"
            if spec is not None
            else (not req.symbol.upper().endswith("-USD"))
        )
        bars_per_year = (
            _BARS_PER_YEAR_EQUITY.get(req.timeframe, 19_656.0)
            if is_equity
            else _BARS_PER_YEAR_CRYPTO.get(req.timeframe, 105_120.0)
        )

        sharpe = 0.0
        sortino = 0.0
        calmar = 0.0

        nav_arr = np.asarray(nav_series, dtype=np.float64)
        if nav_arr.size >= 3:
            bar_rets = np.diff(nav_arr) / np.maximum(nav_arr[:-1], 1e-8)
            mean_r = float(np.mean(bar_rets))
            std_r = float(np.std(bar_rets, ddof=1))
            ann_sqrt = math.sqrt(bars_per_year)
            if std_r > 1e-12:
                sharpe = float(np.clip((mean_r / std_r) * ann_sqrt, -50.0, 50.0))

            downside = np.minimum(bar_rets, 0.0)
            downside_dev = float(np.sqrt(np.mean(downside * downside)))
            if downside_dev > 1e-12:
                sortino = float(np.clip((mean_r / downside_dev) * ann_sqrt, -50.0, 50.0))
            elif mean_r > 0.0:
                sortino = sharpe

            bars_tested = nav_arr.size
            years = max(bars_tested / bars_per_year, 1e-6)
            ann_ret_pct = ((max(final_nav / init_cap, 1e-6) ** (1.0 / min(max(years, 0.01), 100.0))) - 1.0) * 100.0
            if max_dd_pct > 1e-6:
                calmar = float(np.clip(ann_ret_pct / max_dd_pct, -50.0, 50.0))

        pnls = [float(t["realized_pnl"]) for t in trades]
        total_trades = len(pnls)
        wins = [p for p in pnls if p > 0.0]
        losses = [p for p in pnls if p < 0.0]
        win_rate_pct = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        if gross_loss > 1e-8:
            profit_factor = min(99.99, gross_profit / gross_loss)
        elif gross_profit > 0.0:
            profit_factor = 10.0
        else:
            profit_factor = 0.0
        expectancy_usd = (sum(pnls) / total_trades) if total_trades > 0 else 0.0

        regime_breakdown: dict[str, dict[str, Any]] = {}
        for r in _ALL_REGIMES:
            r_pnls = regime_trades[r]
            r_count = len(r_pnls)
            r_wins = sum(1 for p in r_pnls if p > 0.0)
            regime_breakdown[r] = {
                "trades": r_count,
                "wins": r_wins,
                "win_rate_pct": round((r_wins / r_count * 100.0) if r_count > 0 else 0.0, 2),
                "net_pnl": round(sum(r_pnls), 2),
                "bars": regime_bars[r],
            }

        equity_curve = self._downsample_curve(raw_equity_curve, MAX_EQUITY_CURVE_POINTS)

        return BacktestResult(
            symbol=req.symbol,
            timeframe=req.timeframe,
            bars_tested=n - WARMUP_BARS,
            start_time=int(candles[WARMUP_BARS].timestamp),
            end_time=int(candles[-1].timestamp),
            initial_capital=round(init_cap, 2),
            final_nav=round(final_nav, 2),
            total_return_pct=round(total_return_pct, 3),
            buy_and_hold_pct=round(buy_and_hold_pct, 3),
            alpha_pct=round(alpha_pct, 3),
            sharpe_ratio=round(sharpe, 3),
            sortino_ratio=round(sortino, 3),
            calmar_ratio=round(calmar, 3),
            max_drawdown_pct=round(max_dd_pct, 3),
            win_rate_pct=round(win_rate_pct, 2),
            profit_factor=round(profit_factor, 3),
            expectancy_usd=round(expectancy_usd, 2),
            total_trades=total_trades,
            total_fees_usd=round(total_fees, 2),
            equity_curve=equity_curve,
            trades=trades,
            regime_breakdown=regime_breakdown,
        )

    @staticmethod
    def _downsample_curve(curve: list[dict[str, Any]], max_points: int) -> list[dict[str, Any]]:
        m = len(curve)
        if m <= max_points:
            return curve
        indices = np.linspace(0, m - 1, num=max_points, dtype=int)
        seen: set[int] = set()
        out: list[dict[str, Any]] = []
        for idx in indices:
            i = int(idx)
            if i not in seen:
                seen.add(i)
                out.append(curve[i])
        if (m - 1) not in seen:
            out.append(curve[-1])
        return out
