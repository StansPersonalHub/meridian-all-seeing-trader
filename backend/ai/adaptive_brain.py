"""Meridian Bayesian Quant AI Brain — Online Meta-Learner & Expected-Value Trade Gate.

Implements two institutional quantitative intelligence layers:
1. **Self-Learning Online Bayesian + Exponential-Weights Meta-Learner**:
   - Maintains per-agent and per-``(agent, regime)`` Beta-Binomial posteriors
     (``alpha=4.0, beta=4.0`` prior -> 50% baseline) plus exponentially weighted
     realized edge (``ema_edge_bps``).
   - Maps posterior win probability and return skill into a smooth bounded
     reliability multiplier in ``[0.55, 1.75]`` (strictly ``1.0`` initially).
   - Supports full JSON-safe ``export_state()`` / ``load_state()`` for SQLite persistence.

2. **Expected-Value & Multi-Timeframe Confluence Trade Gate**:
   - Vetoes counter-trend entries fighting higher-timeframe (1h + 15m) bias unless
     backed by extreme mean-reversion exhaustion or a strong aligned news catalyst.
   - Estimates calibrated win probability, reward/risk in bps, and roundtrip
     transaction costs (fees + spread + slippage) and vetoes trades whose net
     expected edge falls below ``config.min_ev_edge_bps``.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

from backend.config import DEFAULT_STRATEGY_WEIGHTS
from backend.models import (
    AIBrainStatus,
    AIVerdict,
    BotConfig,
    CompositeSignal,
    MarketRegime,
    OrderBook,
    PositionSide,
)

PRIOR_ALPHA: float = 4.0
PRIOR_BETA: float = 4.0
MIN_MULTIPLIER: float = 0.55
MAX_MULTIPLIER: float = 1.75
MAX_RECENT_THESES: int = 30
EMA_EDGE_ALPHA: float = 0.22
MAX_POSTERIOR_MASS: float = 64.0  # Gentle forgetting cap for non-stationary markets


def _clip(val: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, val)))


def _default_stat() -> dict[str, float]:
    return {
        "alpha": PRIOR_ALPHA,
        "beta": PRIOR_BETA,
        "ema_edge_bps": 0.0,
    }


class MeridianAIBrain:
    """Self-learning Bayesian + exponential-weights meta-learner and EV trade gate."""

    def __init__(self) -> None:
        self._agent_stats: dict[str, dict[str, float]] = {
            name: _default_stat() for name in DEFAULT_STRATEGY_WEIGHTS
        }
        self._regime_stats: dict[str, dict[str, float]] = {}

        self.total_evaluations: int = 0
        self.approved_count: int = 0
        self.vetoed_low_ev: int = 0
        self.vetoed_mtf_conflict: int = 0
        self.vetoed_llm: int = 0
        self.learning_updates: int = 0
        self._recent_theses: deque[dict[str, Any]] = deque(maxlen=MAX_RECENT_THESES)

    # ------------------------------------------------------------------
    # Online Bayesian + Exponential-Weights Meta-Learner
    # ------------------------------------------------------------------

    def _get_or_create_agent_stat(self, agent_name: str) -> dict[str, float]:
        stat = self._agent_stats.get(agent_name)
        if stat is None:
            stat = _default_stat()
            self._agent_stats[agent_name] = stat
        return stat

    def _get_or_create_regime_stat(self, agent_name: str, regime: MarketRegime) -> dict[str, float]:
        key = f"{agent_name}|{regime}"
        stat = self._regime_stats.get(key)
        if stat is None:
            stat = _default_stat()
            self._regime_stats[key] = stat
        return stat

    @staticmethod
    def _posterior_to_multiplier(p_win: float, ema_edge_bps: float) -> float:
        """Map posterior win probability and return skill smoothly into [0.55, 1.75].

        Evaluates to exactly ``1.0`` at the uninformed prior (``p_win=0.5, ema_edge_bps=0.0``).
        """
        logit_shift = 2.6 * (p_win - 0.5) + 0.35 * math.tanh(ema_edge_bps / 80.0)
        return _clip(math.exp(logit_shift), MIN_MULTIPLIER, MAX_MULTIPLIER)

    def get_multiplier(self, agent_name: str, regime: MarketRegime) -> float:
        """Return bounded reliability multiplier in ``[0.55, 1.75]`` for ``(agent_name, regime)``.

        Returns ``1.0`` initially before trade outcomes accumulate.
        """
        g = self._agent_stats.get(agent_name)
        r = self._regime_stats.get(f"{agent_name}|{regime}")

        if g is None and r is None:
            return 1.0

        g_a = float(g["alpha"]) if g is not None else PRIOR_ALPHA
        g_b = float(g["beta"]) if g is not None else PRIOR_BETA
        g_ema = float(g["ema_edge_bps"]) if g is not None else 0.0
        p_global = g_a / max(g_a + g_b, 1e-9)

        if r is not None:
            r_a = float(r["alpha"])
            r_b = float(r["beta"])
            r_ema = float(r["ema_edge_bps"])
            p_regime = r_a / max(r_a + r_b, 1e-9)
            n_regime = max(0.0, (r_a + r_b) - (PRIOR_ALPHA + PRIOR_BETA))
            w_regime = min(0.75, n_regime / (n_regime + 5.0)) if n_regime > 0.0 else 0.0
        else:
            p_regime = p_global
            r_ema = g_ema
            w_regime = 0.0

        p_blend = (1.0 - w_regime) * p_global + w_regime * p_regime
        ema_blend = (1.0 - w_regime) * g_ema + w_regime * r_ema
        return round(self._posterior_to_multiplier(p_blend, ema_blend), 4)

    def _get_global_multiplier(self, agent_name: str) -> float:
        g = self._agent_stats.get(agent_name)
        if g is None:
            return 1.0
        a = float(g["alpha"])
        b = float(g["beta"])
        p = a / max(a + b, 1e-9)
        return round(self._posterior_to_multiplier(p, float(g["ema_edge_bps"])), 4)

    @staticmethod
    def _update_single_stat(stat: dict[str, float], is_win: bool, evidence: float, pnl_bps: float) -> None:
        if is_win:
            stat["alpha"] = float(stat["alpha"]) + evidence
        else:
            stat["beta"] = float(stat["beta"]) + evidence

        # Gentle forgetting toward prior if mass grows very large so learner adapts to regime drift
        mass = stat["alpha"] + stat["beta"]
        if mass > MAX_POSTERIOR_MASS:
            scale = MAX_POSTERIOR_MASS / mass
            stat["alpha"] = max(1.5, stat["alpha"] * scale)
            stat["beta"] = max(1.5, stat["beta"] * scale)

        clipped_bps = _clip(pnl_bps, -500.0, 500.0)
        stat["ema_edge_bps"] = (1.0 - EMA_EDGE_ALPHA) * float(stat["ema_edge_bps"]) + EMA_EDGE_ALPHA * clipped_bps

    def record_trade_outcome(
        self,
        regime: MarketRegime,
        agent_votes: dict[str, float],
        side: PositionSide,
        realized_pnl_pct: float,
    ) -> None:
        """Update Bayesian posteriors & return skill for agents aligned with the closed trade."""
        dir_sign = 1.0 if side == "LONG" else -1.0
        pnl_pct = float(realized_pnl_pct)
        pnl_bps = pnl_pct * 100.0
        is_win = pnl_pct > 0.0

        for agent_name, vote in agent_votes.items():
            alignment = float(vote) * dir_sign
            if alignment > 0.12:
                evidence = _clip(0.35 + 0.65 * alignment, 0.35, 1.0)
                g_stat = self._get_or_create_agent_stat(agent_name)
                r_stat = self._get_or_create_regime_stat(agent_name, regime)
                self._update_single_stat(g_stat, is_win, evidence, pnl_bps)
                self._update_single_stat(r_stat, is_win, evidence, pnl_bps)

        self.learning_updates += 1

    def record_llm_veto(
        self,
        symbol: str,
        thesis: str,
        expected_edge_bps: float = 0.0,
        action: str = "HOLD",
        regime: MarketRegime = "MEAN_REVERTING",
        composite_score: float = 0.0,
        htf_bias: float = 0.0,
        timestamp: float = 0.0,
    ) -> None:
        """Record an optional LLM Strategist overlay veto in counters and recent theses."""
        self.vetoed_llm += 1
        self._recent_theses.append(
            {
                "timestamp": float(timestamp),
                "symbol": symbol,
                "action": action,
                "regime": regime,
                "verdict": "VETO_LLM",
                "expected_edge_bps": round(float(expected_edge_bps), 2),
                "composite_score": round(float(composite_score), 3),
                "htf_bias": round(float(htf_bias), 4),
                "thesis": thesis,
            }
        )

    # ------------------------------------------------------------------
    # Expected-Value & MTF Confluence Trade Gate
    # ------------------------------------------------------------------

    def evaluate_trade_gate(
        self,
        signal: CompositeSignal,
        orderbook: OrderBook | None,
        config: BotConfig,
        record_stats: bool = True,
    ) -> tuple[AIVerdict, float, str]:
        """Evaluate MTF confluence and expected fee-adjusted edge for a candidate signal."""
        if signal.action == "HOLD":
            if record_stats:
                self.total_evaluations += 1
            return ("HOLD", 0.0, "Composite conviction below entry threshold.")

        d = 1.0 if signal.action in ("BUY", "STRONG_BUY") else -1.0

        # Calibrated win probability and net expected value in basis points
        p_win = _clip(
            0.45
            + 0.16 * (abs(float(signal.composite_score)) / 100.0)
            + 0.08 * float(signal.confidence)
            + 0.07 * max(0.0, float(signal.htf_bias) * d),
            0.42,
            0.72,
        )
        entry_px = max(float(signal.target_entry), 1e-9)
        tp_bps = abs(float(signal.take_profit) - entry_px) / entry_px * 10000.0
        sl_bps = abs(entry_px - float(signal.stop_loss)) / entry_px * 10000.0

        spread_bps = (
            float(orderbook.spread_bps)
            if (orderbook is not None and float(orderbook.spread_bps) > 0.0)
            else 2.0
        )
        roundtrip_cost_bps = 2.0 * float(config.taker_fee_bps) + spread_bps + 2.5
        expected_edge_bps = round(p_win * tp_bps - (1.0 - p_win) * sl_bps - roundtrip_cost_bps, 2)

        verdict: AIVerdict
        thesis: str

        # 1. Multi-Timeframe Conflict Filter
        mtf_vetoed = False
        if bool(config.mtf_filter_enabled) and (float(signal.htf_bias) * d < -0.25):
            news_vote = 0.0
            for agent in signal.agents:
                if agent.agent_name == "news_sentiment":
                    news_vote = float(agent.score)
                    break

            extreme_mr = (d > 0.0 and float(signal.rsi_14) < 26.0) or (
                d < 0.0 and float(signal.rsi_14) > 74.0
            )
            strong_news = (news_vote * d) > 0.45

            if not (extreme_mr or strong_news):
                mtf_vetoed = True
                verdict = "VETO_MTF_CONFLICT"
                thesis = (
                    f"VETO MTF conflict: {signal.action} opposes HTF bias {signal.htf_bias:+.2f} "
                    f"(RSI {signal.rsi_14:.1f}, news {news_vote:+.2f}; est. EV {expected_edge_bps:+.1f}bps)."
                )

        # 2. Expected-Value & Fee-Edge Gate
        if not mtf_vetoed:
            min_ev = float(config.min_ev_edge_bps)
            if expected_edge_bps < min_ev:
                verdict = "VETO_LOW_EV"
                thesis = (
                    f"VETO low EV: net edge {expected_edge_bps:+.1f}bps < min {min_ev:.1f}bps "
                    f"(p_win {p_win * 100.0:.1f}%, TP {tp_bps:.0f}bps, SL {sl_bps:.0f}bps, "
                    f"cost {roundtrip_cost_bps:.1f}bps)."
                )
            else:
                rr = tp_bps / max(sl_bps, 1e-6)
                verdict = "APPROVE"
                thesis = (
                    f"APPROVE {signal.action}: net EV {expected_edge_bps:+.1f}bps "
                    f"(p_win {p_win * 100.0:.1f}%, R:R {rr:.2f}, HTF {signal.htf_bias:+.2f}, "
                    f"cost {roundtrip_cost_bps:.1f}bps)."
                )

        if record_stats:
            self.total_evaluations += 1
            if verdict == "APPROVE":
                self.approved_count += 1
            elif verdict == "VETO_LOW_EV":
                self.vetoed_low_ev += 1
            elif verdict == "VETO_MTF_CONFLICT":
                self.vetoed_mtf_conflict += 1

            self._recent_theses.append(
                {
                    "timestamp": float(signal.timestamp),
                    "symbol": signal.symbol,
                    "action": signal.action,
                    "regime": signal.regime,
                    "verdict": verdict,
                    "expected_edge_bps": expected_edge_bps,
                    "composite_score": float(signal.composite_score),
                    "htf_bias": float(signal.htf_bias),
                    "thesis": thesis,
                }
            )

        return (verdict, expected_edge_bps, thesis)

    # ------------------------------------------------------------------
    # Status Reporting & SQLite State Persistence
    # ------------------------------------------------------------------

    def get_status(
        self,
        llm_provider: str | None = None,
        llm_active: bool = False,
    ) -> AIBrainStatus:
        """Return a serializable ``AIBrainStatus`` snapshot for REST/WS telemetry."""
        agent_names = list(DEFAULT_STRATEGY_WEIGHTS.keys())
        for name in self._agent_stats:
            if name not in agent_names:
                agent_names.append(name)

        learned_multipliers: dict[str, float] = {}
        posterior_win_rate: dict[str, float] = {}
        for name in agent_names:
            stat = self._agent_stats.get(name, _default_stat())
            learned_multipliers[name] = round(self._get_global_multiplier(name), 3)
            p = float(stat["alpha"]) / max(float(stat["alpha"]) + float(stat["beta"]), 1e-9)
            posterior_win_rate[name] = round(p, 4)

        mode = (
            f"Meridian Bayesian Quant AI + {llm_provider}"
            if (llm_active and llm_provider)
            else "Meridian Bayesian Quant AI"
        )

        return AIBrainStatus(
            mode=mode,
            llm_provider=llm_provider,
            llm_active=bool(llm_active),
            total_evaluations=self.total_evaluations,
            approved_count=self.approved_count,
            vetoed_low_ev=self.vetoed_low_ev,
            vetoed_mtf_conflict=self.vetoed_mtf_conflict,
            vetoed_llm=self.vetoed_llm,
            learning_updates=self.learning_updates,
            learned_multipliers=learned_multipliers,
            agent_posterior_win_rate=posterior_win_rate,
            recent_theses=list(reversed(self._recent_theses)),
        )

    def export_state(self) -> dict[str, Any]:
        """Export complete JSON-serializable state for SQLite KV persistence."""
        return {
            "agent_stats": {
                k: {
                    "alpha": round(float(v["alpha"]), 6),
                    "beta": round(float(v["beta"]), 6),
                    "ema_edge_bps": round(float(v["ema_edge_bps"]), 4),
                }
                for k, v in self._agent_stats.items()
            },
            "regime_stats": {
                k: {
                    "alpha": round(float(v["alpha"]), 6),
                    "beta": round(float(v["beta"]), 6),
                    "ema_edge_bps": round(float(v["ema_edge_bps"]), 4),
                }
                for k, v in self._regime_stats.items()
            },
            "total_evaluations": int(self.total_evaluations),
            "approved_count": int(self.approved_count),
            "vetoed_low_ev": int(self.vetoed_low_ev),
            "vetoed_mtf_conflict": int(self.vetoed_mtf_conflict),
            "vetoed_llm": int(self.vetoed_llm),
            "learning_updates": int(self.learning_updates),
            "recent_theses": list(self._recent_theses),
        }

    def load_state(self, data: dict[str, Any]) -> None:
        """Hydrate Bayesian posteriors, counters, and thesis history from persisted dict."""
        if not isinstance(data, dict):
            return

        agent_stats = data.get("agent_stats")
        if isinstance(agent_stats, dict):
            for name, raw in agent_stats.items():
                if isinstance(raw, dict):
                    self._agent_stats[str(name)] = {
                        "alpha": max(0.5, float(raw.get("alpha", PRIOR_ALPHA))),
                        "beta": max(0.5, float(raw.get("beta", PRIOR_BETA))),
                        "ema_edge_bps": float(raw.get("ema_edge_bps", 0.0)),
                    }

        regime_stats = data.get("regime_stats")
        if isinstance(regime_stats, dict):
            self._regime_stats.clear()
            for key, raw in regime_stats.items():
                if isinstance(raw, dict):
                    self._regime_stats[str(key)] = {
                        "alpha": max(0.5, float(raw.get("alpha", PRIOR_ALPHA))),
                        "beta": max(0.5, float(raw.get("beta", PRIOR_BETA))),
                        "ema_edge_bps": float(raw.get("ema_edge_bps", 0.0)),
                    }

        self.total_evaluations = max(0, int(data.get("total_evaluations", 0)))
        self.approved_count = max(0, int(data.get("approved_count", 0)))
        self.vetoed_low_ev = max(0, int(data.get("vetoed_low_ev", 0)))
        self.vetoed_mtf_conflict = max(0, int(data.get("vetoed_mtf_conflict", 0)))
        self.vetoed_llm = max(0, int(data.get("vetoed_llm", 0)))
        self.learning_updates = max(0, int(data.get("learning_updates", 0)))

        theses = data.get("recent_theses")
        if isinstance(theses, list):
            self._recent_theses = deque(
                (t for t in theses if isinstance(t, dict)),
                maxlen=MAX_RECENT_THESES,
            )
