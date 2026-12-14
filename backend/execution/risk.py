"""Institutional risk management: ATR volatility targeting, fractional Kelly sizing,
drawdown circuit breaker, and pre-trade exposure checks.
"""

from __future__ import annotations

from backend.models import BotConfig, Position, RiskState, RiskStatus


MIN_NOTIONAL_USD = 100.0
MIN_STOP_DISTANCE_PCT = 0.0035
CASH_COLLATERAL_BUFFER = 0.92


class RiskManager:
    """Computes ATR-targeted position sizes, tracks drawdown state, and gates new entries."""

    def __init__(self) -> None:
        self._max_drawdown_pct: float = 0.0

    def reset(self) -> None:
        """Reset tracked session high-water drawdown."""
        self._max_drawdown_pct = 0.0

    @staticmethod
    def compute_vix_vol_multiplier(vix: float | None, enabled: bool = True) -> tuple[float, str]:
        """Dynamic VIX portfolio volatility-targeting ('Cash is a Position' discipline).

        - VIX < 20:       1.00x (Normal)
        - 20 <= VIX < 25: 1.00x -> 0.70x linear taper (Cautious)
        - 25 <= VIX < 32: 0.70x -> 0.45x linear taper (Defensive)
        - VIX >= 32:      0.30x crisis sizing (Crisis Cash-First)
        """
        if not enabled or vix is None or vix <= 0.0:
            return 1.0, "Normal"
        v = float(vix)
        if v < 20.0:
            return 1.0, "Normal"
        if v < 25.0:
            mult = 1.0 - ((v - 20.0) / 5.0) * 0.30
            return round(mult, 3), "Cautious"
        if v < 32.0:
            mult = 0.70 - ((v - 25.0) / 7.0) * 0.25
            return round(mult, 3), "Defensive"
        return 0.30, "Crisis Cash-First"

    def compute_position_size(
        self,
        nav: float,
        cash: float,
        entry_price: float,
        stop_loss: float,
        signal_confidence: float,
        current_gross_exposure: float,
        config: BotConfig,
        fx_rate: float = 1.0,
        vix: float | None = None,
        take_profit: float | None = None,
        expected_edge_bps: float | None = None,
        same_side_correlations: list[float] | None = None,
    ) -> float:
        """Compute risk-targeted base asset quantity using ATR stop distance, Quarter-Kelly, correlation variance scaling, and VIX vol-targeting."""
        if nav <= 0.0 or cash <= 0.0 or entry_price <= 0.0:
            return 0.0

        safe_fx = float(fx_rate) if (fx_rate is not None and fx_rate > 0.0) else 1.0
        confidence = max(0.0, min(1.0, float(signal_confidence)))
        risk_pct = max(0.0, float(config.risk_per_trade_pct)) / 100.0
        if risk_pct <= 0.0:
            return 0.0

        vol_enabled = bool(getattr(config, "vix_vol_targeting_enabled", True))
        vol_mult, _ = self.compute_vix_vol_multiplier(vix, enabled=vol_enabled)

        # True Quarter-Kelly edge scaling when TP & net EV are supplied (else smooth confidence curve)
        if (
            bool(getattr(config, "quarter_kelly_sizing", True))
            and take_profit is not None
            and expected_edge_bps is not None
        ):
            from backend.execution.portfolio_optimizer import compute_quarter_kelly_multiplier

            kelly_mult, _ = compute_quarter_kelly_multiplier(
                expected_edge_bps=float(expected_edge_bps),
                entry_price=float(entry_price),
                stop_loss=float(stop_loss),
                take_profit=float(take_profit),
                signal_confidence=confidence,
                kelly_fraction=0.25,
                base_risk_pct=float(config.risk_per_trade_pct),
            )
            kelly_scale = kelly_mult * vol_mult
        else:
            kelly_scale = (0.65 + 0.55 * confidence) * vol_mult

        # Correlation-adjusted portfolio variance dampener across open same-side positions
        corr_damp = 1.0
        if same_side_correlations:
            from backend.execution.portfolio_optimizer import compute_correlation_dampener

            corr_damp = compute_correlation_dampener(same_side_correlations)

        risk_budget_acct = nav * risk_pct * kelly_scale * corr_damp
        risk_budget_usd = risk_budget_acct * safe_fx

        stop_distance = max(abs(entry_price - stop_loss), entry_price * MIN_STOP_DISTANCE_PCT)
        raw_qty = risk_budget_usd / stop_distance
        raw_notional_usd = raw_qty * entry_price

        max_pos_notional_usd = (
            nav * (max(0.0, float(config.max_position_pct)) / 100.0) * vol_mult * corr_damp * safe_fx
        )
        max_gross_notional_acct = nav * (max(0.0, float(config.max_gross_exposure_pct)) / 100.0)
        remaining_headroom_usd = max(0.0, max_gross_notional_acct - max(0.0, current_gross_exposure)) * safe_fx
        cash_buffer_cap_usd = max(0.0, cash * CASH_COLLATERAL_BUFFER) * safe_fx

        capped_notional_usd = min(
            raw_notional_usd,
            max_pos_notional_usd,
            remaining_headroom_usd,
            cash_buffer_cap_usd,
        )
        capped_notional_acct = capped_notional_usd / safe_fx
        if capped_notional_acct < MIN_NOTIONAL_USD:
            return 0.0

        return capped_notional_usd / entry_price

    def evaluate_risk_state(
        self,
        nav: float,
        day_start_nav: float,
        peak_nav: float,
        positions: dict[str, Position],
        kill_switch_active: bool,
        config: BotConfig,
        historical_max_drawdown_pct: float = 0.0,
        vix: float | None = None,
        sector_exposures_pct: dict[str, float] | None = None,
    ) -> RiskState:
        """Evaluate portfolio-wide risk telemetry, drawdown circuit breaker, VIX posture, and operational status."""
        daily_pnl = nav - day_start_nav
        daily_pnl_pct = (daily_pnl / day_start_nav * 100.0) if day_start_nav > 0.0 else 0.0

        effective_peak = max(peak_nav, nav)
        current_drawdown_pct = (
            ((effective_peak - nav) / effective_peak) * 100.0 if effective_peak > 0.0 else 0.0
        )
        current_drawdown_pct = max(0.0, current_drawdown_pct)

        max_dd = max(self._max_drawdown_pct, historical_max_drawdown_pct, current_drawdown_pct)
        self._max_drawdown_pct = max_dd

        gross_exposure_usd = 0.0
        for pos in positions.values():
            if pos.notional_value > 0.0:
                gross_exposure_usd += abs(pos.notional_value)
            else:
                mark = pos.current_price if pos.current_price > 0.0 else pos.entry_price
                gross_exposure_usd += abs(pos.quantity * mark)

        gross_exposure_pct = (gross_exposure_usd / nav * 100.0) if nav > 0.0 else 0.0
        open_positions_count = len(positions)

        daily_limit = abs(float(config.daily_drawdown_limit_pct))
        circuit_breaker_tripped = daily_pnl_pct <= (-daily_limit + 1e-9)

        vol_enabled = bool(getattr(config, "vix_vol_targeting_enabled", True))
        vol_mult, vol_posture = self.compute_vix_vol_multiplier(vix, enabled=vol_enabled)

        daily_loss_pct = max(0.0, -daily_pnl_pct)
        if kill_switch_active or circuit_breaker_tripped:
            status: RiskStatus = "HALTED"
        elif (
            daily_loss_pct >= 0.5 * daily_limit
            or current_drawdown_pct >= 0.5 * daily_limit
            or gross_exposure_pct >= 0.75 * float(config.max_gross_exposure_pct)
            or vol_mult <= 0.55
        ):
            status = "CAUTION"
        else:
            status = "NOMINAL"

        return RiskState(
            daily_pnl=round(daily_pnl, 4),
            daily_pnl_pct=round(daily_pnl_pct, 4),
            max_drawdown_pct=round(max_dd, 4),
            current_drawdown_pct=round(current_drawdown_pct, 4),
            gross_exposure_usd=round(gross_exposure_usd, 4),
            gross_exposure_pct=round(gross_exposure_pct, 4),
            open_positions_count=open_positions_count,
            circuit_breaker_tripped=circuit_breaker_tripped,
            kill_switch_active=kill_switch_active,
            status=status,
            vol_target_multiplier=vol_mult,
            vol_posture=vol_posture,
            sector_exposures_pct=dict(sector_exposures_pct or {}),
        )

    def can_open_position(
        self,
        symbol: str,
        notional: float,
        risk_state: RiskState,
        positions: dict[str, Position],
        config: BotConfig,
        nav: float | None = None,
        sector_cluster: str | None = None,
        current_sector_exposure: float = 0.0,
        max_same_side_correlation: float = 0.0,
        correlated_with_symbol: str | None = None,
    ) -> tuple[bool, str]:
        """Pre-trade risk gate enforcing exposure, sector concentration, and pairwise correlation limits."""
        if risk_state.kill_switch_active:
            return False, "Kill switch active — trading halted"

        if risk_state.circuit_breaker_tripped:
            return (
                False,
                f"Daily drawdown circuit breaker tripped ({risk_state.daily_pnl_pct:.2f}% <= -{config.daily_drawdown_limit_pct:.2f}%)",
            )

        if symbol in positions:
            return False, f"Position already open for {symbol}"

        if notional < MIN_NOTIONAL_USD:
            return False, f"Order notional ${notional:.2f} below ${MIN_NOTIONAL_USD:.0f} minimum"

        if risk_state.gross_exposure_pct >= float(config.max_gross_exposure_pct) - 1e-9:
            return (
                False,
                f"Gross exposure cap reached ({risk_state.gross_exposure_pct:.1f}% >= {config.max_gross_exposure_pct:.1f}%)",
            )

        inferred_nav: float
        if nav is not None and nav > 0.0:
            inferred_nav = nav
        elif risk_state.gross_exposure_pct > 1e-9:
            inferred_nav = risk_state.gross_exposure_usd / (risk_state.gross_exposure_pct / 100.0)
        else:
            inferred_nav = max(1.0, config.initial_capital + risk_state.daily_pnl)

        projected_gross_pct = (risk_state.gross_exposure_usd + notional) / inferred_nav * 100.0
        if projected_gross_pct > float(config.max_gross_exposure_pct) + 1e-6:
            return (
                False,
                f"Gross exposure cap exceeded ({projected_gross_pct:.1f}% > {config.max_gross_exposure_pct:.1f}%)",
            )

        # Sector Concentration Cap (prevents disguised single-sector bets like NVDA+AMD+ASML+MU)
        max_sector_pct = float(getattr(config, "max_sector_exposure_pct", 30.0))
        if sector_cluster and max_sector_pct > 0.0:
            projected_sector_pct = (max(0.0, current_sector_exposure) + notional) / inferred_nav * 100.0
            if projected_sector_pct > max_sector_pct + 1e-6:
                return (
                    False,
                    f"Sector cap exceeded: {sector_cluster} would reach {projected_sector_pct:.1f}% > {max_sector_pct:.1f}% limit",
                )

        # Empirical Pairwise Correlation Cap (blocks stacking highly correlated same-side trades)
        corr_limit = float(getattr(config, "max_pair_correlation", 0.80))
        if max_same_side_correlation >= corr_limit and correlated_with_symbol:
            return (
                False,
                f"Correlation cap: {symbol} has {max_same_side_correlation:.2f} return correlation with open {correlated_with_symbol} (>= {corr_limit:.2f})",
            )

        return True, "Approved"
