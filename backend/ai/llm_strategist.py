"""Pluggable LLM Strategist Overlay for Meridian v2.0 All-Seeing Eye.

Auto-detects ``GEMINI_API_KEY``, ``OPENAI_API_KEY``, or ``OLLAMA_URL`` from
``os.environ``. When no provider is configured, immediately approves with a
clear status message deferring to the built-in Bayesian Quant AI Brain.
When configured, queries the provider with a strict 4.0-second timeout for a
structured JSON verdict ``{"approve": true|false, "thesis": "..."}`` and fails
open cleanly on timeout or transport error so live execution is never blocked.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

import httpx

from backend.models import CompositeSignal, MacroContext, NewsItem

logger = logging.getLogger("meridian.ai.llm")

DEFAULT_TIMEOUT_S: float = 4.0
DEFAULT_GEMINI_MODEL: str = "gemini-2.0-flash"
DEFAULT_OPENAI_MODEL: str = "gpt-4o-mini"
DEFAULT_OLLAMA_MODEL: str = "llama3.2"

_INACTIVE_MSG = (
    "Built-in Bayesian Quant AI active "
    "(set GEMINI_API_KEY, OPENAI_API_KEY, or OLLAMA_URL in .env to enable LLM overlay)."
)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw LLM text, tolerating fenced markdown blocks."""
    cleaned = text.strip()
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


class LLMStrategist:
    """Optional pluggable LLM qualitative risk & catalyst review overlay."""

    def __init__(self, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.timeout_s = float(timeout_s)

    def _detect_provider(self) -> tuple[str | None, str]:
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if gemini_key:
            return ("Gemini", gemini_key)

        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if openai_key:
            return ("OpenAI", openai_key)

        ollama_url = os.environ.get("OLLAMA_URL", "").strip()
        if ollama_url:
            return ("Ollama", ollama_url)

        return (None, "")

    @property
    def provider_name(self) -> str | None:
        provider, _ = self._detect_provider()
        return provider

    @property
    def is_active(self) -> bool:
        return self.provider_name is not None

    @staticmethod
    def _build_prompt(
        signal: CompositeSignal,
        headlines: list[NewsItem],
        macro: MacroContext,
        graph_context: str = "",
    ) -> str:
        top_agents = sorted(
            signal.agents,
            key=lambda a: abs(a.weighted_contribution),
            reverse=True,
        )[:4]
        agent_summary = "; ".join(
            f"{a.agent_name}={a.score:+.2f} (w={a.weight:.2f}, contrib={a.weighted_contribution:+.1f})"
            for a in top_agents
        )
        news_lines = [
            f"- [{h.impact}/{h.category}] ({h.sentiment_score:+.2f}) {h.title}"
            for h in headlines[:5]
        ]
        news_block = "\n".join(news_lines) if news_lines else "- No recent headlines."
        memory_block = f"\nLong-Term Knowledge Graph Memory:\n{graph_context}\n" if graph_context else ""

        return (
            "You are a senior quantitative risk strategist reviewing a candidate systematic trade.\n"
            "Return STRICT JSON ONLY with schema: {\"approve\": true|false, \"thesis\": \"<=25 word rationale\"}.\n"
            "Veto (approve=false) ONLY if there is an obvious headline/macro contradiction, regime trap, or severe asymmetric risk.\n\n"
            f"Candidate: {signal.symbol} {signal.action} | Regime: {signal.regime}\n"
            f"Score: {signal.composite_score:+.1f}/100 | Confidence: {signal.confidence:.2f} | "
            f"HTF Bias: {signal.htf_bias:+.2f} | Est EV: {signal.expected_edge_bps:+.1f}bps\n"
            f"Entry: {signal.target_entry} | SL: {signal.stop_loss} | TP: {signal.take_profit} | "
            f"RSI(14): {signal.rsi_14:.1f} | ADX(14): {signal.adx_14:.1f}\n"
            f"Top Agents: {agent_summary}\n"
            f"Macro: Fear&Greed={macro.fear_greed_value} ({macro.fear_greed_label}, 24h delta {macro.fear_greed_delta_24h:+d}), "
            f"Crypto Breadth={macro.crypto_breadth_pct:.1f}%, Median 1h Ret={macro.median_1h_return_pct:+.2f}%, "
            f"Avg News Sent={macro.avg_news_sentiment:+.2f}\n"
            f"Headlines:\n{news_block}\n"
            f"{memory_block}"
        )

    async def review_candidate(
        self,
        signal: CompositeSignal,
        headlines: list[NewsItem],
        macro: MacroContext,
        graph_context: str = "",
    ) -> tuple[bool, str]:
        """Review a trade candidate via configured LLM provider (fail-open on error/timeout)."""
        provider, credential = self._detect_provider()
        if provider is None:
            return (True, _INACTIVE_MSG)

        prompt = self._build_prompt(signal, headlines, macro, graph_context=graph_context)

        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                if provider == "Gemini":
                    raw_text = await self._call_gemini(client, credential, prompt)
                elif provider == "OpenAI":
                    raw_text = await self._call_openai(client, credential, prompt)
                else:
                    raw_text = await self._call_ollama(client, credential, prompt)

            parsed = _extract_json_object(raw_text)
            if parsed is None:
                logger.warning("%s returned unparseable JSON payload; failing open.", provider)
                return (
                    True,
                    f"{provider} response unparseable; failed open to Built-in Bayesian Quant AI.",
                )

            approve = bool(parsed.get("approve", True))
            thesis = str(parsed.get("thesis", "")).strip()
            if not thesis:
                thesis = (
                    f"{provider} approved {signal.symbol} {signal.action}."
                    if approve
                    else f"{provider} vetoed {signal.symbol} {signal.action} on qualitative risk."
                )
            return (approve, f"[{provider}] {thesis}")

        except Exception as exc:
            logger.warning("%s review failed (%s); failing open.", provider, exc)
            return (
                True,
                f"{provider} overlay unavailable/timeout; failed open to Built-in Bayesian Quant AI.",
            )

    @staticmethod
    async def _call_gemini(client: httpx.AsyncClient, api_key: str, prompt: str) -> str:
        model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        resp = await client.post(
            url,
            params={"key": api_key},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.1,
                    "maxOutputTokens": 180,
                    "responseMimeType": "application/json",
                },
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        candidates = payload.get("candidates") or []
        if not candidates:
            return ""
        parts = (candidates[0].get("content") or {}).get("parts") or []
        return str(parts[0].get("text", "")) if parts else ""

    @staticmethod
    async def _call_openai(client: httpx.AsyncClient, api_key: str, prompt: str) -> str:
        model = os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "temperature": 0.1,
                "max_tokens": 180,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a concise systematic trading risk strategist returning strict JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        choices = payload.get("choices") or []
        if not choices:
            return ""
        return str((choices[0].get("message") or {}).get("content", ""))

    @staticmethod
    async def _call_ollama(client: httpx.AsyncClient, ollama_url: str, prompt: str) -> str:
        model = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL
        endpoint = f"{ollama_url.rstrip('/')}/api/generate"
        resp = await client.post(
            endpoint,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.1},
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        return str(payload.get("response", ""))
