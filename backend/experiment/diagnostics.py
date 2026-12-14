"""Institutional Transaction-Cost Analysis (TCA) & Self-Diagnostic Attribution Engine.

Computes publication-grade post-trade analytics directly from closed paper trades:
  1. Transaction-Cost Analysis (TCA): total fees, weighted slippage (bps), gross vs net PnL,
     and total execution drag as a % of initial capital.
  2. Per-Agent Expectancy & Attribution: which of the 7 alpha agents generated positive
     expectancy vs negative drag on real closed trades.
  3. Session / Time-of-Day Attribution (America/New_York buckets): Morning, Midday, Afternoon,
     and 24/7 Crypto Overnight/Weekend.
  4. Sector Cluster Breakdown: PnL & win rate per canonical sector cluster.
  5. Data-Driven Actionable Recommendations (generated strictly from observed live metrics).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from backend.models import TradeRecord
from backend.strategies.cross_sectional import get_sector_cluster

NY_TZ = ZoneInfo("America/New_York")


def _session_bucket(trade: TradeRecord) -> str:
    """Classify a trade into an America/New_York market session bucket."""
    if "-" in trade.symbol:
        return "Crypto 24/7"
    dt_ny = datetime.fromtimestamp(trade.timestamp, tz=NY_TZ)
    mins = dt_ny.hour * 60 + dt_ny.minute
    if 570 <= mins < 690:  # 09:30 - 11:30 ET
        return "US Morning (09:30-11:30 ET)"
    if 690 <= mins < 840:  # 11:30 - 14:00 ET
        return "US Midday (11:30-14:00 ET)"
    if 840 <= mins <= 960:  # 14:00 - 16:00 ET
        return "US Afternoon (14:00-16:00 ET)"
    return "US Extended Hours"


def compute_tca_and_diagnostics(
    trades: list[TradeRecord],
    initial_capital: float = 5000.0,
    currency: str = "EUR",
) -> dict[str, Any]:
    """Compute institutional TCA, per-agent expectancy, time-of-day, and sector diagnostics."""
    all_trades = list(trades or [])
    closed = [t for t in all_trades if t.action != "OPEN"]

    # 1. Transaction-Cost Analysis (TCA) across ALL fills (entries + exits)
    total_fees = sum(float(t.fee_usd) for t in all_trades)
    total_notional_acct = 0.0
    weighted_slip_num = 0.0
    est_slippage_cost_acct = 0.0

    for t in all_trades:
        fx = float(t.fx_rate_used) if (t.fx_rate_used and t.fx_rate_used > 0) else 1.08
        denom = fx if currency.upper() == "EUR" else 1.0
        notional_acct = abs(float(t.quantity) * float(t.fill_price)) / denom
        slip_bps = max(0.0, float(t.slippage_bps))
        total_notional_acct += notional_acct
        weighted_slip_num += notional_acct * slip_bps
        est_slippage_cost_acct += notional_acct * (slip_bps / 10000.0)

    avg_slippage_bps = (weighted_slip_num / total_notional_acct) if total_notional_acct > 0.0 else 0.0
    avg_fee_bps = (total_fees / total_notional_acct * 10000.0) if total_notional_acct > 0.0 else 0.0
    total_execution_drag = total_fees + est_slippage_cost_acct
    drag_pct_of_capital = (total_execution_drag / initial_capital * 100.0) if initial_capital > 0.0 else 0.0

    net_realized_pnl = sum(float(t.realized_pnl) for t in closed)
    gross_realized_pnl = net_realized_pnl + total_fees

    # 2. Per-Agent Expectancy & Attribution on closed trades
    agent_agg: dict[str, dict[str, float]] = {}
    for t in closed:
        pnl = float(t.realized_pnl)
        contribs = t.agent_contributions or {}
        total_abs = sum(abs(float(v)) for v in contribs.values())
        if total_abs <= 1e-9:
            continue
        for ag, val in contribs.items():
            share = abs(float(val)) / total_abs
            rec = agent_agg.setdefault(ag, {"trades": 0.0, "wins": 0.0, "attributed_pnl": 0.0, "avg_share_sum": 0.0})
            rec["trades"] += 1.0
            if pnl > 0:
                rec["wins"] += 1.0
            rec["attributed_pnl"] += pnl * share
            rec["avg_share_sum"] += share

    agent_attribution: list[dict[str, Any]] = []
    for ag, rec in agent_agg.items():
        cnt = int(rec["trades"])
        wr = (rec["wins"] / cnt * 100.0) if cnt > 0 else 0.0
        agent_attribution.append(
            {
                "agent": ag,
                "trades": cnt,
                "win_rate_pct": round(wr, 1),
                "attributed_pnl": round(rec["attributed_pnl"], 2),
                "avg_weight_pct": round((rec["avg_share_sum"] / max(1, cnt)) * 100.0, 1),
            }
        )
    agent_attribution.sort(key=lambda x: x["attributed_pnl"], reverse=True)

    # 3. Session / Time-of-Day Breakdown
    session_agg: dict[str, dict[str, float]] = {}
    for t in closed:
        bkt = _session_bucket(t)
        rec = session_agg.setdefault(bkt, {"trades": 0.0, "wins": 0.0, "pnl": 0.0})
        rec["trades"] += 1.0
        if float(t.realized_pnl) > 0:
            rec["wins"] += 1.0
        rec["pnl"] += float(t.realized_pnl)

    session_breakdown = [
        {
            "session": k,
            "trades": int(v["trades"]),
            "win_rate_pct": round((v["wins"] / max(1.0, v["trades"])) * 100.0, 1),
            "net_pnl": round(v["pnl"], 2),
        }
        for k, v in sorted(session_agg.items(), key=lambda kv: kv[1]["pnl"], reverse=True)
    ]

    # 4. Sector Cluster Breakdown
    sector_agg: dict[str, dict[str, float]] = {}
    for t in closed:
        sec = get_sector_cluster(t.symbol)
        rec = sector_agg.setdefault(sec, {"trades": 0.0, "wins": 0.0, "pnl": 0.0})
        rec["trades"] += 1.0
        if float(t.realized_pnl) > 0:
            rec["wins"] += 1.0
        rec["pnl"] += float(t.realized_pnl)

    sector_breakdown = [
        {
            "sector": k,
            "trades": int(v["trades"]),
            "win_rate_pct": round((v["wins"] / max(1.0, v["trades"])) * 100.0, 1),
            "net_pnl": round(v["pnl"], 2),
        }
        for k, v in sorted(sector_agg.items(), key=lambda kv: kv[1]["pnl"], reverse=True)
    ]

    # 5. Strictly Data-Driven Recommendations
    recommendations: list[str] = []
    if len(closed) < 10:
        recommendations.append(
            f"Sample size building ({len(closed)}/30 closed trades): keep parameters frozen until >= 30 closed trades before any tuning."
        )
    else:
        if agent_attribution:
            best_ag = agent_attribution[0]
            worst_ag = agent_attribution[-1]
            if best_ag["attributed_pnl"] > 0:
                recommendations.append(
                    f"Top alpha driver: `{best_ag['agent']}` ({best_ag['attributed_pnl']:+.2f} {currency}, {best_ag['win_rate_pct']:.1f}% WR across {best_ag['trades']} trades)."
                )
            if worst_ag["attributed_pnl"] < -15.0:
                recommendations.append(
                    f"Underperforming agent: `{worst_ag['agent']}` ({worst_ag['attributed_pnl']:+.2f} {currency}) — monitor Bayesian weight decay."
                )
        if avg_slippage_bps > 12.0:
            recommendations.append(
                f"Elevated slippage ({avg_slippage_bps:.1f} bps avg): consider raising min_equity_dollar_volume_usd or min_ev_edge_bps."
            )
        else:
            recommendations.append(
                f"Execution quality strong: avg slippage {avg_slippage_bps:.2f} bps, avg fee {avg_fee_bps:.2f} bps (total drag {drag_pct_of_capital:.2f}% of capital)."
            )

    return {
        "currency": currency,
        "total_fills": len(all_trades),
        "closed_trades": len(closed),
        "tca": {
            "total_volume_traded": round(total_notional_acct, 2),
            "total_fees": round(total_fees, 4),
            "est_slippage_cost": round(est_slippage_cost_acct, 4),
            "total_execution_drag": round(total_execution_drag, 4),
            "drag_pct_of_capital": round(drag_pct_of_capital, 3),
            "avg_slippage_bps": round(avg_slippage_bps, 2),
            "avg_fee_bps": round(avg_fee_bps, 2),
            "gross_realized_pnl": round(gross_realized_pnl, 2),
            "net_realized_pnl": round(net_realized_pnl, 2),
        },
        "agent_attribution": agent_attribution,
        "session_breakdown": session_breakdown,
        "sector_breakdown": sector_breakdown,
        "recommendations": recommendations,
    }
