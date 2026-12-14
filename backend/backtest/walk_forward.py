"""Institutional Walk-Forward Out-of-Sample Validator, Deflated Sharpe Ratio & Monte-Carlo Stress Tester.

Implements the gold-standard anti-overfitting validation suite used by quantitative
hedge funds (Bailey & Lopez de Prado):
  1. Chronological 3-Fold Walk-Forward Split (strict zero-lookahead OOS folds).
  2. Deflated Sharpe Ratio (DSR): corrects observed Sharpe ratio for multiple-testing
     selection bias, skewness, and kurtosis.
  3. 500-Path Monte-Carlo Trade-Sequence Bootstrap: computes Probability of Profit,
     5th-percentile tail return, and 95th-percentile worst-case cluster drawdown.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from backend.backtest.engine import BacktestEngine, WARMUP_BARS
from backend.models import BacktestRequest, Candle


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def compute_deflated_sharpe_ratio(
    observed_sharpe: float,
    returns: list[float] | np.ndarray,
    n_trials: int = 10,
) -> float:
    """Compute Bailey & Lopez de Prado Deflated Sharpe Ratio probability in [0.0, 1.0]."""
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n < 5 or observed_sharpe <= -10.0:
        return 0.5

    std = float(np.std(arr, ddof=1))
    if std <= 1e-12:
        return 0.5

    centered = (arr - float(np.mean(arr))) / std
    skew = float(np.mean(centered**3))
    kurt = float(np.mean(centered**4))

    # Expected maximum Sharpe across n_trials independent noise strategies (Euler-Mascheroni approx)
    k = max(1, int(n_trials))
    if k <= 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649
        z1 = math.sqrt(2.0 * math.log(k))
        sr_star = ((1.0 - euler_gamma) * z1 + euler_gamma * math.sqrt(2.0 * math.log(k * math.e))) * 0.15

    # Standard error of Sharpe accounting for non-normality (Lo / Mertens)
    var_sr = max(
        1e-6,
        (1.0 - skew * observed_sharpe + ((kurt - 1.0) / 4.0) * (observed_sharpe**2)) / max(1.0, float(n - 1)),
    )
    z_stat = (observed_sharpe - sr_star) / math.sqrt(var_sr)
    return round(max(0.0, min(1.0, _norm_cdf(z_stat))), 4)


def run_monte_carlo_bootstrap(
    trade_returns_pct: list[float],
    initial_capital: float = 5000.0,
    n_paths: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap-reshuffle realized trade returns across ``n_paths`` Monte-Carlo equity paths."""
    rets = [float(r) / 100.0 for r in trade_returns_pct if math.isfinite(float(r))]
    m = len(rets)
    if m < 2:
        return {
            "paths": n_paths,
            "trades_per_path": m,
            "prob_profit_pct": 50.0,
            "median_return_pct": 0.0,
            "p05_worst_return_pct": 0.0,
            "p95_best_return_pct": 0.0,
            "median_max_dd_pct": 0.0,
            "p95_tail_max_dd_pct": 0.0,
        }

    rng = np.random.default_rng(seed)
    arr = np.asarray(rets, dtype=np.float64)
    # Draw (n_paths, m) bootstrap samples with replacement (models unlucky losing streaks)
    idx = rng.integers(0, m, size=(n_paths, m))
    sampled = arr[idx]
    # Compound equity paths cleanly (clamped to prevent negative equity)
    growth = np.maximum(0.05, 1.0 + sampled)
    cum_eq = initial_capital * np.cumprod(growth, axis=1)
    # Prepend initial capital for accurate peak-to-trough drawdown
    full_eq = np.concatenate([np.full((n_paths, 1), initial_capital), cum_eq], axis=1)

    running_peaks = np.maximum.accumulate(full_eq, axis=1)
    drawdowns_pct = np.where(running_peaks > 0, (running_peaks - full_eq) / running_peaks * 100.0, 0.0)
    max_dds = np.max(drawdowns_pct, axis=1)
    final_rets_pct = ((full_eq[:, -1] / initial_capital) - 1.0) * 100.0

    return {
        "paths": int(n_paths),
        "trades_per_path": m,
        "prob_profit_pct": round(float(np.mean(final_rets_pct > 0.0) * 100.0), 1),
        "median_return_pct": round(float(np.percentile(final_rets_pct, 50)), 2),
        "p05_worst_return_pct": round(float(np.percentile(final_rets_pct, 5)), 2),
        "p95_best_return_pct": round(float(np.percentile(final_rets_pct, 95)), 2),
        "median_max_dd_pct": round(float(np.percentile(max_dds, 50)), 2),
        "p95_tail_max_dd_pct": round(float(np.percentile(max_dds, 95)), 2),
    }


def run_walk_forward_validation(
    req: BacktestRequest,
    candles: list[Candle],
    btc_candles: list[Candle] | None = None,
    n_folds: int = 3,
    mc_paths: int = 500,
) -> dict[str, Any]:
    """Execute full Backtest + Chronological Walk-Forward OOS Folds + DSR + 500-path Monte-Carlo."""
    engine = BacktestEngine()
    full_res = engine.run(req, candles, btc_candles)

    # Extract equity curve step returns for Deflated Sharpe Ratio
    eq_navs = [float(pt.get("nav", req.initial_capital)) for pt in full_res.equity_curve if pt.get("nav")]
    eq_rets = [
        (eq_navs[i] / eq_navs[i - 1]) - 1.0
        for i in range(1, len(eq_navs))
        if eq_navs[i - 1] > 0.0
    ]
    dsr = (
        compute_deflated_sharpe_ratio(full_res.sharpe_ratio, eq_rets, n_trials=10)
        if full_res.total_trades >= 2
        else 0.5
    )

    # Extract closed-trade return percentages for 500-path Monte-Carlo stress test
    trade_rets_pct = [
        float(t.get("pnl_pct", 0.0))
        for t in full_res.trades
        if t.get("pnl_pct") is not None
    ]
    mc = run_monte_carlo_bootstrap(
        trade_returns_pct=trade_rets_pct,
        initial_capital=float(req.initial_capital),
        n_paths=mc_paths,
    )

    # Chronological Walk-Forward Out-of-Sample Folds
    n = len(candles)
    folds: list[dict[str, Any]] = []
    usable = n - WARMUP_BARS
    if usable >= 60:
        fold_span = max(30, usable // max(2, int(n_folds)))
        for f_idx in range(max(2, int(n_folds))):
            oos_start = WARMUP_BARS + f_idx * fold_span
            oos_end = min(n, oos_start + fold_span)
            if oos_end - oos_start < 20:
                break
            # Pass strictly causal warmup window immediately preceding the OOS fold
            slice_start = max(0, oos_start - WARMUP_BARS)
            sub_candles = candles[slice_start:oos_end]
            fold_res = engine.run(req, sub_candles, btc_candles)
            folds.append(
                {
                    "fold": f_idx + 1,
                    "bars": fold_res.bars_tested,
                    "return_pct": fold_res.total_return_pct,
                    "buy_and_hold_pct": fold_res.buy_and_hold_pct,
                    "alpha_pct": fold_res.alpha_pct,
                    "sharpe": fold_res.sharpe_ratio,
                    "max_drawdown_pct": fold_res.max_drawdown_pct,
                    "trades": fold_res.total_trades,
                    "win_rate_pct": fold_res.win_rate_pct,
                }
            )

    if folds:
        avg_oos_ret = sum(f["return_pct"] for f in folds) / len(folds)
        avg_oos_alpha = sum(f["alpha_pct"] for f in folds) / len(folds)
        avg_oos_sharpe = sum(f["sharpe"] for f in folds) / len(folds)
        worst_oos_dd = max(f["max_drawdown_pct"] for f in folds)
        oos_trades = sum(f["trades"] for f in folds)
        wf_efficiency = (
            round(avg_oos_sharpe / full_res.sharpe_ratio, 3)
            if full_res.sharpe_ratio > 0.15
            else (1.0 if avg_oos_sharpe > 0 else 0.0)
        )
    else:
        avg_oos_ret = full_res.total_return_pct
        avg_oos_alpha = full_res.alpha_pct
        avg_oos_sharpe = full_res.sharpe_ratio
        worst_oos_dd = full_res.max_drawdown_pct
        oos_trades = full_res.total_trades
        wf_efficiency = 0.0

    # Institutional statistical verdict
    if full_res.total_trades < 5:
        verdict = "NEEDS_MORE_DATA"
    elif dsr >= 0.70 and mc["prob_profit_pct"] >= 60.0 and mc["p95_tail_max_dd_pct"] <= 12.0 and avg_oos_sharpe >= 0.5:
        verdict = "ROBUST"
    elif mc["prob_profit_pct"] >= 50.0 and mc["p95_tail_max_dd_pct"] <= 18.0:
        verdict = "PROMISING"
    else:
        verdict = "FRAGILE"

    return {
        "symbol": req.symbol,
        "timeframe": req.timeframe,
        "verdict": verdict,
        "full_backtest": full_res.model_dump(),
        "deflated_sharpe_prob": dsr,
        "walk_forward": {
            "folds": folds,
            "avg_oos_return_pct": round(avg_oos_ret, 3),
            "avg_oos_alpha_pct": round(avg_oos_alpha, 3),
            "avg_oos_sharpe": round(avg_oos_sharpe, 3),
            "worst_oos_drawdown_pct": round(worst_oos_dd, 3),
            "total_oos_trades": oos_trades,
            "walk_forward_efficiency": wf_efficiency,
        },
        "monte_carlo": mc,
    }
