"""Institutional Fractional Kelly & Correlation-Adjusted Portfolio Optimizer.

Upgrades independent per-trade sizing to portfolio-variance-aware allocation:
  1. Quarter-Kelly Edge Sizing: computes the mathematically optimal Kelly fraction
     f* = (p * b - q) / b from live payoff asymmetry (b = TP / SL) and implied
     posterior win probability p, scaled safely by 0.25x (Quarter-Kelly) into a
     bounded risk multiplier [0.55x, 1.35x].
  2. Correlation Variance Dampener: when adding a new position with moderate positive
     return correlations [c_1, c_2, ...] against existing same-side holdings, scales
     position size by 1 / sqrt(1 + sum(max(0, c_i))) in [0.50x, 1.00x] so aggregate
     portfolio variance stays constant across correlated themes.
"""

from __future__ import annotations

import math
from typing import Iterable


def compute_quarter_kelly_multiplier(
    expected_edge_bps: float,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    signal_confidence: float = 0.5,
    kelly_fraction: float = 0.25,
    base_risk_pct: float = 1.0,
) -> tuple[float, dict[str, float]]:
    """Return a safe Quarter-Kelly risk multiplier in [0.55, 1.35] plus diagnostics."""
    if entry_price <= 0.0:
        return 1.0, {"kelly_full_pct": 0.0, "kelly_quarter_pct": 0.0, "payoff_ratio": 1.5, "implied_p_win": 0.5}

    sl_dist = max(abs(entry_price - stop_loss), entry_price * 0.0035)
    tp_dist = max(abs(take_profit - entry_price), sl_dist * 1.1)
    payoff_b = max(0.5, min(5.0, tp_dist / sl_dist))

    sl_bps = (sl_dist / entry_price) * 10000.0
    tp_bps = (tp_dist / entry_price) * 10000.0

    # Solve E[R] = p * tp_bps - (1 - p) * sl_bps = expected_edge_bps for implied win prob p
    denom = tp_bps + sl_bps
    if denom > 1e-6:
        implied_p = (expected_edge_bps + sl_bps) / denom
    else:
        implied_p = 0.50
    # Blend conservatively with confidence prior to avoid extreme estimates on tiny stops
    conf = max(0.0, min(1.0, float(signal_confidence)))
    p_win = max(0.30, min(0.75, 0.75 * implied_p + 0.25 * (0.45 + 0.22 * conf)))
    q_loss = 1.0 - p_win

    # Exact Kelly criterion fraction: f* = (p * b - q) / b
    f_star = max(0.0, (p_win * payoff_b - q_loss) / payoff_b)
    quarter_kelly_pct = f_star * max(0.05, min(0.50, float(kelly_fraction))) * 100.0

    # Calibrate smoothly around a 3.5% Quarter-Kelly reference (1.0x nominal risk)
    ref_kelly = max(2.5, float(base_risk_pct) * 3.5)
    if quarter_kelly_pct <= 0.0:
        mult = 0.55
    else:
        ratio = quarter_kelly_pct / ref_kelly
        mult = max(0.55, min(1.35, 0.55 + 0.50 * math.tanh(ratio * 0.90) + 0.16 * min(ratio, 2.0)))

    return round(mult, 4), {
        "kelly_full_pct": round(f_star * 100.0, 2),
        "kelly_quarter_pct": round(quarter_kelly_pct, 2),
        "payoff_ratio": round(payoff_b, 3),
        "implied_p_win": round(p_win, 4),
    }


def compute_correlation_dampener(same_side_correlations: Iterable[float]) -> float:
    """Portfolio variance scaling factor 1 / sqrt(1 + sum(max(0, c_i))) bounded in [0.50, 1.00]."""
    pos_sum = sum(max(0.0, min(1.0, float(c))) for c in same_side_correlations if c is not None)
    if pos_sum <= 1e-6:
        return 1.0
    damp = 1.0 / math.sqrt(1.0 + pos_sum)
    return round(max(0.50, min(1.0, damp)), 4)
