"""Strictly-Causal 2-State Constant-Velocity Kalman Filter for Financial Price Series.

Implements a zero-lookahead 1D state-space model on log-prices:
    State:       x_t = [level_t, velocity_t]^T
    Transition:  x_t = F * x_{t-1} + w_t,   F = [[1, 1], [0, 1]]
    Observation: z_t = H * x_t + v_t,       H = [1, 0]

Why quant desks prefer Kalman state-space filtering over raw EMAs:
  1. Adaptive gain automatically smooths high-noise chop while reacting sharply to
     genuine structural drift (lower phase lag + fewer whipsaws).
  2. Directly outputs `velocity_z` (drift velocity normalized by local volatility)
     and `innovation_z` (z-scored surprise vs 1-step-ahead Kalman prediction),
     providing an orthogonal signal-to-noise ratio (`trend_snr`) for trend agents.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def kalman_trend_filter(
    closes: np.ndarray,
    process_noise: float = 1e-5,
    obs_noise: float = 5e-4,
) -> dict[str, float]:
    """Run strictly-causal 2-state constant-velocity Kalman filter on ``closes``.

    Returns the latest state diagnostics (zero lookahead):
      - ``level``: filtered price level (exp of log-level)
      - ``velocity_bps``: estimated per-bar log-drift in basis points
      - ``velocity_z``: velocity divided by realized bar return std (dimensionless z-score)
      - ``innovation_z``: latest 1-step-ahead prediction error normalized by innovation std
      - ``trend_snr``: signal-to-noise ratio in [0, 1] measuring trend purity
      - ``kalman_signal``: bounded directional score in [-1.0, +1.0]
    """
    n = int(closes.size)
    if n < 8:
        px = float(closes[-1]) if n > 0 else 0.0
        return {
            "level": px,
            "velocity_bps": 0.0,
            "velocity_z": 0.0,
            "innovation_z": 0.0,
            "trend_snr": 0.0,
            "kalman_signal": 0.0,
        }

    safe_c = np.maximum(closes.astype(np.float64), 1e-12)
    log_p = np.log(safe_c)

    # Adaptive observation noise R calibrated strictly from causal log-returns variance
    rets = np.diff(log_p)
    win = min(40, rets.size)
    ret_var = float(np.var(rets[-win:], ddof=1)) if win >= 2 else 1e-6
    ret_std = math.sqrt(max(ret_var, 1e-10))
    r_val = max(obs_noise * ret_var * 200.0, ret_var * 0.85, 1e-9)
    q_level = max(process_noise * ret_var * 50.0, ret_var * 0.04, 1e-11)
    q_vel = max(process_noise * ret_var * 10.0, ret_var * 0.008, 1e-12)

    # Initial state: [log_p[0], 0.0] and diagonal covariance P
    x0 = float(log_p[0])
    x1 = 0.0
    p00 = ret_var
    p01 = 0.0
    p10 = 0.0
    p11 = ret_var * 0.1

    last_innov = 0.0
    last_s = max(r_val, 1e-10)

    # Strictly causal forward pass (O(N), pure scalar float arithmetic for ~0.05ms speed)
    for idx in range(1, n):
        # Predict: x_pred = F * x, P_pred = F * P * F^T + Q
        xp0 = x0 + x1
        xp1 = x1

        pp00 = p00 + p10 + p01 + p11 + q_level
        pp01 = p01 + p11
        pp10 = p10 + p11
        pp11 = p11 + q_vel

        # Update: y = z - H * x_pred, S = pp00 + R, K = [pp00/S, pp10/S]
        z = float(log_p[idx])
        y = z - xp0
        s = pp00 + r_val
        if s <= 1e-15:
            s = 1e-15
        k0 = pp00 / s
        k1 = pp10 / s

        x0 = xp0 + k0 * y
        x1 = xp1 + k1 * y

        p00 = (1.0 - k0) * pp00
        p01 = (1.0 - k0) * pp01
        p10 = pp10 - k1 * pp00
        p11 = max(1e-14, pp11 - k1 * pp01)

        last_innov = y
        last_s = s

    filtered_level = math.exp(x0)
    velocity_bps = x1 * 10000.0
    velocity_z = x1 / max(ret_std, 1e-6)
    innovation_z = last_innov / math.sqrt(max(last_s, 1e-12))

    # Signal-to-noise ratio of Kalman drift vs local bar noise
    trend_snr = min(1.0, abs(velocity_z) / (abs(velocity_z) + 0.65))
    # Bounded directional score in [-1, +1]
    kalman_signal = math.tanh(velocity_z * 1.8) * (0.55 + 0.45 * trend_snr)

    return {
        "level": round(filtered_level, 6),
        "velocity_bps": round(velocity_bps, 3),
        "velocity_z": round(velocity_z, 4),
        "innovation_z": round(innovation_z, 4),
        "trend_snr": round(trend_snr, 4),
        "kalman_signal": round(max(-1.0, min(1.0, kalman_signal)), 4),
    }
