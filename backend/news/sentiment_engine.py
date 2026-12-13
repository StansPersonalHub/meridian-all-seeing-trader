"""Real-Time Financial News Ingestion & Domain-Calibrated NLP Sentiment Engine."""

from __future__ import annotations

import asyncio
import email.utils
import hashlib
import html
import logging
import math
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import httpx

from backend.config import NEWS_RSS_FEEDS, UNIVERSE
from backend.models import ImpactTier, NewsCategory, NewsItem, SymbolSentiment

logger = logging.getLogger(__name__)

# Multi-word financial / crypto / macro sentiment phrases (scored before single words).
PHRASE_LEXICON: dict[str, float] = {
    # Bullish multi-word phrases
    "all-time high": 0.85,
    "all time high": 0.85,
    "record high": 0.80,
    "spot etf inflow": 0.85,
    "spot etf inflows": 0.85,
    "etf inflow": 0.75,
    "etf inflows": 0.75,
    "net inflow": 0.70,
    "net inflows": 0.70,
    "etf approval": 0.90,
    "spot etf approved": 0.92,
    "regulatory approval": 0.80,
    "rate cut": 0.72,
    "rate cuts": 0.72,
    "interest rate cut": 0.75,
    "beat estimates": 0.78,
    "beats estimates": 0.78,
    "beat expectations": 0.78,
    "beats expectations": 0.78,
    "tops estimates": 0.75,
    "earnings beat": 0.78,
    "revenue beat": 0.72,
    "guidance raised": 0.76,
    "raises guidance": 0.76,
    "price target raised": 0.65,
    "raises price target": 0.65,
    "institutional adoption": 0.80,
    "institutional buying": 0.78,
    "institutional inflow": 0.78,
    "whale accumulation": 0.72,
    "bull run": 0.75,
    "bull market": 0.70,
    "short squeeze": 0.68,
    "golden cross": 0.62,
    "strong demand": 0.68,
    "strong growth": 0.65,
    "strong buy": 0.72,
    "upgraded to buy": 0.72,
    "upgrade to buy": 0.72,
    "buy the dip": 0.55,
    "soft landing": 0.62,
    "cooling inflation": 0.68,
    "inflation cools": 0.68,
    "inflation slows": 0.62,
    "dovish fed": 0.68,
    "strategic reserve": 0.72,
    "treasury reserve": 0.65,
    "new partnership": 0.55,
    "major partnership": 0.65,
    "share buyback": 0.58,
    "stock buyback": 0.58,
    "record revenue": 0.80,
    "record profit": 0.80,
    "breaks out": 0.65,
    "breaks above": 0.60,
    "fears ease": 0.60,
    "easing fears": 0.60,
    "rally extends": 0.62,
    "momentum builds": 0.55,
    # Bearish multi-word phrases
    "sec lawsuit": -0.88,
    "sec sues": -0.88,
    "sec probe": -0.75,
    "sec investigation": -0.78,
    "regulatory crackdown": -0.82,
    "criminal charges": -0.88,
    "fraud charges": -0.90,
    "smart contract exploit": -0.92,
    "security breach": -0.85,
    "data breach": -0.72,
    "rug pull": -0.92,
    "flash crash": -0.85,
    "bank run": -0.88,
    "chapter 11": -0.92,
    "files for bankruptcy": -0.95,
    "rate hike": -0.72,
    "rate hikes": -0.72,
    "interest rate hike": -0.75,
    "hawkish fed": -0.68,
    "sticky inflation": -0.65,
    "hot inflation": -0.68,
    "inflation surges": -0.72,
    "missed expectations": -0.78,
    "misses expectations": -0.78,
    "missed estimates": -0.78,
    "misses estimates": -0.78,
    "earnings miss": -0.78,
    "revenue miss": -0.72,
    "guidance cut": -0.78,
    "cuts guidance": -0.78,
    "lowers guidance": -0.76,
    "price target cut": -0.65,
    "cuts price target": -0.65,
    "downgraded to sell": -0.75,
    "credit downgrade": -0.75,
    "etf outflow": -0.72,
    "etf outflows": -0.72,
    "net outflow": -0.68,
    "net outflows": -0.68,
    "spot etf outflow": -0.78,
    "bear market": -0.72,
    "death cross": -0.62,
    "mass liquidation": -0.82,
    "mass liquidations": -0.82,
    "long liquidation": -0.72,
    "long liquidations": -0.72,
    "sell-off": -0.70,
    "sell off": -0.70,
    "record low": -0.78,
    "all-time low": -0.82,
    "breaks below": -0.62,
    "falls below": -0.58,
    "trade war": -0.68,
    "recession fears": -0.72,
    "recession risk": -0.65,
    "whale dump": -0.75,
    "heavy selling": -0.68,
    "weak demand": -0.68,
    "supply glut": -0.55,
    "antitrust lawsuit": -0.75,
    "export ban": -0.75,
    "export restrictions": -0.68,
    "export curbs": -0.68,
    "halted trading": -0.72,
    "trading halted": -0.72,
    "withdrawals paused": -0.88,
    "withdrawals halted": -0.88,
}

# Single-word domain lexicon (bullish > 0, bearish < 0).
WORD_LEXICON: dict[str, float] = {
    # Bullish terms
    "bullish": 0.72,
    "surge": 0.70,
    "surges": 0.72,
    "surged": 0.68,
    "surging": 0.70,
    "soar": 0.72,
    "soars": 0.74,
    "soared": 0.70,
    "soaring": 0.72,
    "skyrocket": 0.80,
    "skyrockets": 0.80,
    "rally": 0.65,
    "rallies": 0.66,
    "rallied": 0.62,
    "rallying": 0.65,
    "breakout": 0.66,
    "rebound": 0.56,
    "rebounds": 0.58,
    "rebounded": 0.54,
    "recovery": 0.52,
    "recovers": 0.54,
    "jump": 0.55,
    "jumps": 0.58,
    "jumped": 0.54,
    "climb": 0.45,
    "climbs": 0.48,
    "climbed": 0.44,
    "gain": 0.45,
    "gains": 0.48,
    "gained": 0.44,
    "rise": 0.40,
    "rises": 0.42,
    "rising": 0.42,
    "advance": 0.42,
    "advances": 0.44,
    "outperform": 0.65,
    "outperforms": 0.66,
    "outperformed": 0.62,
    "outperforming": 0.64,
    "boost": 0.48,
    "boosts": 0.48,
    "boosted": 0.48,
    "positive": 0.40,
    "highs": 0.48,
    "upgrade": 0.62,
    "upgrades": 0.62,
    "upgraded": 0.65,
    "adoption": 0.60,
    "approval": 0.68,
    "approved": 0.72,
    "approves": 0.72,
    "inflow": 0.62,
    "inflows": 0.65,
    "accumulation": 0.58,
    "accumulating": 0.58,
    "boom": 0.62,
    "booming": 0.64,
    "expansion": 0.48,
    "growth": 0.42,
    "profit": 0.42,
    "profits": 0.44,
    "profitable": 0.48,
    "optimism": 0.52,
    "optimistic": 0.54,
    "upside": 0.55,
    "milestone": 0.48,
    "momentum": 0.40,
    "dovish": 0.58,
    "stimulus": 0.55,
    "resilient": 0.46,
    "breakthrough": 0.62,
    "partnership": 0.42,
    "launch": 0.35,
    "launches": 0.36,
    "buyback": 0.52,
    "record": 0.38,
    "beats": 0.62,
    "beat": 0.58,
    "strong": 0.42,
    "stronger": 0.48,
    "exceed": 0.55,
    "exceeds": 0.56,
    "exceeded": 0.55,
    "green": 0.30,
    "ath": 0.78,
    # Bearish terms
    "bearish": -0.72,
    "crash": -0.82,
    "crashes": -0.84,
    "crashed": -0.80,
    "crashing": -0.82,
    "plunge": -0.78,
    "plunges": -0.80,
    "plunged": -0.76,
    "plunging": -0.78,
    "collapse": -0.84,
    "collapses": -0.85,
    "collapsed": -0.82,
    "tumble": -0.68,
    "tumbles": -0.70,
    "tumbled": -0.66,
    "slump": -0.64,
    "slumps": -0.66,
    "slumped": -0.62,
    "tank": -0.72,
    "tanks": -0.74,
    "tanked": -0.70,
    "plummet": -0.78,
    "plummets": -0.80,
    "plummeted": -0.76,
    "drop": -0.48,
    "drops": -0.50,
    "dropped": -0.46,
    "fall": -0.44,
    "falls": -0.46,
    "falling": -0.46,
    "decline": -0.48,
    "declines": -0.50,
    "declined": -0.46,
    "slide": -0.50,
    "slides": -0.52,
    "slid": -0.48,
    "selloff": -0.70,
    "sell": -0.38,
    "sells": -0.40,
    "selling": -0.42,
    "lows": -0.48,
    "unwind": -0.42,
    "unwinds": -0.42,
    "unwinding": -0.42,
    "damaged": -0.52,
    "rout": -0.72,
    "wipeout": -0.78,
    "dump": -0.65,
    "dumps": -0.68,
    "dumping": -0.68,
    "hack": -0.86,
    "hacked": -0.88,
    "hacker": -0.78,
    "hackers": -0.78,
    "exploit": -0.85,
    "exploited": -0.86,
    "breach": -0.75,
    "stolen": -0.78,
    "drained": -0.82,
    "scam": -0.80,
    "fraud": -0.85,
    "bankruptcy": -0.92,
    "bankrupt": -0.90,
    "insolvency": -0.90,
    "insolvent": -0.88,
    "default": -0.78,
    "liquidation": -0.72,
    "liquidations": -0.76,
    "liquidated": -0.74,
    "lawsuit": -0.74,
    "sued": -0.72,
    "sues": -0.72,
    "indicted": -0.82,
    "ban": -0.74,
    "banned": -0.76,
    "crackdown": -0.76,
    "sanctions": -0.68,
    "delisting": -0.80,
    "delisted": -0.82,
    "delists": -0.80,
    "downgrade": -0.68,
    "downgrades": -0.68,
    "downgraded": -0.70,
    "outflow": -0.62,
    "outflows": -0.66,
    "recession": -0.74,
    "stagflation": -0.76,
    "inflation": -0.35,
    "tariff": -0.50,
    "tariffs": -0.54,
    "hawkish": -0.58,
    "warning": -0.52,
    "warns": -0.48,
    "warned": -0.48,
    "fear": -0.52,
    "fears": -0.54,
    "panic": -0.72,
    "crisis": -0.74,
    "risk": -0.28,
    "risks": -0.28,
    "volatile": -0.25,
    "downside": -0.55,
    "loss": -0.52,
    "losses": -0.54,
    "deficit": -0.42,
    "layoffs": -0.52,
    "misses": -0.62,
    "missed": -0.60,
    "weak": -0.48,
    "weaker": -0.52,
    "weakness": -0.50,
    "slowdown": -0.54,
    "contraction": -0.58,
    "investigation": -0.60,
    "probe": -0.56,
    "fined": -0.60,
    "penalty": -0.58,
    "bubble": -0.50,
    "overvalued": -0.52,
    "rejected": -0.64,
    "rejects": -0.64,
    "delayed": -0.44,
    "delay": -0.42,
    "halt": -0.58,
    "halted": -0.62,
    "outage": -0.64,
    "downtime": -0.60,
}

# Negation triggers flipping polarity within a 1-3 word context window.
NEGATION_WORDS: set[str] = {
    "not",
    "no",
    "never",
    "neither",
    "nor",
    "without",
    "fails",
    "failed",
    "failing",
    "denies",
    "denied",
    "deny",
    "unlikely",
    "doubt",
    "doubts",
    "rejects",
    "rejected",
    "avoids",
    "avoided",
    "avoid",
    "cancels",
    "canceled",
    "cancelled",
    "wont",
    "won't",
    "doesnt",
    "doesn't",
    "didnt",
    "didn't",
    "isnt",
    "isn't",
    "cannot",
    "cant",
    "can't",
    "hardly",
    "barely",
    "ease",
    "eases",
    "eased",
    "easing",
    "abates",
    "fades",
    "receding",
}

NEGATION_BIGRAMS: set[tuple[str, str]] = {
    ("fails", "to"),
    ("failed", "to"),
    ("failing", "to"),
    ("unlikely", "to"),
    ("no", "longer"),
    ("less", "likely"),
    ("fears", "ease"),
    ("easing", "fears"),
    ("rules", "out"),
    ("ruled", "out"),
    ("holds", "off"),
    ("backs", "off"),
}

INTENSIFIERS: dict[str, float] = {
    "surges": 1.30,
    "plunges": 1.30,
    "massive": 1.35,
    "record": 1.30,
    "sharply": 1.30,
    "unexpected": 1.28,
    "unexpectedly": 1.28,
    "dramatically": 1.32,
    "historic": 1.30,
    "explosive": 1.35,
    "severe": 1.32,
    "major": 1.22,
    "huge": 1.25,
    "heavily": 1.25,
    "aggressively": 1.25,
    "strongly": 1.25,
    "significantly": 1.22,
    "rapidly": 1.20,
    "steep": 1.25,
    "brutal": 1.32,
    "extreme": 1.32,
    "unprecedented": 1.32,
    "slightly": 0.72,
    "modestly": 0.75,
    "mildly": 0.75,
    "marginally": 0.70,
    "cautiously": 0.80,
}

SOURCE_CREDIBILITY: dict[str, float] = {
    "CNBC Markets": 1.15,
    "Yahoo Finance": 1.10,
    "Google Finance Wire": 1.00,
    "Cointelegraph": 0.95,
}

MACRO_KEYWORDS: tuple[str, ...] = (
    "fed",
    "federal reserve",
    "cpi",
    "pce",
    "inflation",
    "rate cut",
    "rate cuts",
    "rate hike",
    "rate hikes",
    "fomc",
    "treasury",
    "tariff",
    "tariffs",
    "recession",
    "gdp",
    "powell",
    "payroll",
    "payrolls",
    "interest rate",
    "central bank",
)

HIGH_IMPACT_CATALYSTS: tuple[str, ...] = (
    "hack",
    "hacked",
    "exploit",
    "bankruptcy",
    "insolvency",
    "sec lawsuit",
    "sec sues",
    "etf approval",
    "spot etf",
    "rate cut",
    "rate hike",
    "fomc",
    "cpi",
    "all-time high",
    "flash crash",
    "liquidation",
    "liquidations",
    "delisting",
    "emergency",
    "federal reserve",
    "powell",
    "tariff",
    "tariffs",
    "recession",
    "earnings",
    "criminal charges",
    "withdrawals halted",
)

# Ambiguous short English keywords that require uppercase or ticker prefix / context
CASE_SENSITIVE_KEYWORDS: set[str] = {"link", "sol", "ev", "strategy"}

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_TOKEN_RE = re.compile(r"[a-z0-9']+|[a-z0-9]+-[a-z0-9]+")
_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _clean_html(raw: str) -> str:
    if not raw:
        return ""
    unescaped = html.unescape(raw)
    no_tags = _HTML_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", no_tags).strip()


def _title_hash(title: str) -> str:
    norm = _ALNUM_RE.sub("", title.lower())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def _parse_datetime(raw: str | None, fallback_ts: float) -> float:
    if not raw:
        return fallback_ts
    raw = raw.strip()
    if not raw:
        return fallback_ts

    # Try RFC 2822 (RSS 2.0 pubDate)
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            ts = dt.timestamp()
            return min(ts, fallback_ts)
    except (TypeError, ValueError, OverflowError):
        pass

    # Try ISO 8601 (Atom published / updated)
    try:
        iso = raw.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ts = dt.timestamp()
        return min(ts, fallback_ts)
    except (TypeError, ValueError, OverflowError):
        pass

    return fallback_ts


class NewsSentimentEngine:
    """Concurrent RSS/Atom news aggregator with domain-calibrated financial NLP."""

    USER_AGENT = "Mozilla/5.0 MeridianQuant/1.0"
    MAX_ARTICLES = 200
    HALF_LIFE_HOURS = 4.0

    def __init__(self, timeout: float = 10.0) -> None:
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self._articles_by_id: dict[str, NewsItem] = {}
        self._ordered_articles: list[NewsItem] = []
        self._sentiments: dict[str, SymbolSentiment] = {
            spec.symbol: SymbolSentiment(symbol=spec.symbol) for spec in UNIVERSE
        }

        # Precompile regex matchers for fast symbol tagging
        self._symbol_patterns: dict[str, list[tuple[re.Pattern[str], bool]]] = {}
        for spec in UNIVERSE:
            patterns: list[tuple[re.Pattern[str], bool]] = []
            base_ticker = spec.symbol.split("-")[0]
            # Exact $TICKER or full symbol (e.g. $BTC, BTC-USD)
            patterns.append((re.compile(rf"(?<!\w)\${re.escape(base_ticker)}\b", re.IGNORECASE), False))
            if "-" in spec.symbol:
                patterns.append((re.compile(rf"\b{re.escape(spec.symbol)}\b", re.IGNORECASE), False))
            # Standalone uppercase ticker
            patterns.append((re.compile(rf"\b{re.escape(base_ticker)}\b"), True))

            for kw in spec.keywords:
                kw_low = kw.lower()
                if kw_low in CASE_SENSITIVE_KEYWORDS:
                    # Require capitalized/uppercase occurrence (e.g., LINK, SOL, EV, Strategy)
                    if kw_low == "strategy":
                        patterns.append((re.compile(r"\bStrategy\b"), True))
                    else:
                        patterns.append((re.compile(rf"\b{re.escape(kw.upper())}s?\b"), True))
                else:
                    escaped = re.escape(kw_low)
                    patterns.append((re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE), False))
            self._symbol_patterns[spec.symbol] = patterns

        self._macro_patterns: list[re.Pattern[str]] = [
            re.compile(rf"(?<!\w){re.escape(kw)}(?!\w)", re.IGNORECASE) for kw in MACRO_KEYWORDS
        ]
        # Sort phrases longest-first so more specific multi-word phrases match before substrings
        self._sorted_phrases: list[tuple[str, float, re.Pattern[str]]] = [
            (phrase, weight, re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE))
            for phrase, weight in sorted(PHRASE_LEXICON.items(), key=lambda kv: len(kv[0]), reverse=True)
        ]

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                headers={
                    "User-Agent": self.USER_AGENT,
                    "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, */*",
                },
                timeout=httpx.Timeout(self._timeout),
                follow_redirects=True,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def refresh_news(self) -> list[NewsItem]:
        """Poll all configured RSS/Atom feeds concurrently, deduplicate, score, and aggregate."""
        tasks = [self._fetch_feed(source, url) for source, url in NEWS_RSS_FEEDS]
        feed_results = await asyncio.gather(*tasks, return_exceptions=True)

        now = time.time()
        for res in feed_results:
            if isinstance(res, Exception):
                logger.warning("RSS feed fetch exception: %s", res)
                continue
            for item in res:
                existing = self._articles_by_id.get(item.id)
                if existing is None or item.published_at > existing.published_at:
                    self._articles_by_id[item.id] = item

        ordered = sorted(
            self._articles_by_id.values(),
            key=lambda x: x.published_at,
            reverse=True,
        )[: self.MAX_ARTICLES]
        self._ordered_articles = ordered
        self._articles_by_id = {item.id: item for item in ordered}

        self._recompute_sentiments(now)
        return list(self._ordered_articles)

    async def _fetch_feed(self, source: str, url: str) -> list[NewsItem]:
        client = self._get_client()
        try:
            resp = await client.get(url)
            if resp.status_code >= 400:
                logger.warning("RSS HTTP %d from %s (%s)", resp.status_code, source, url)
                return []
            return self._parse_feed_xml(resp.text, source)
        except httpx.HTTPError as exc:
            logger.warning("RSS HTTP error from %s: %s", source, exc)
            return []
        except Exception as exc:
            logger.warning("RSS unexpected error from %s: %s", source, exc)
            return []

    def _parse_feed_xml(self, xml_text: str, source: str) -> list[NewsItem]:
        """Parse RSS 2.0 and Atom XML feeds resiliently."""
        if not xml_text or not xml_text.strip():
            return []

        cleaned_xml = _XML_CTRL_RE.sub("", xml_text).strip()
        try:
            root = ET.fromstring(cleaned_xml)
        except ET.ParseError as exc:
            logger.warning("XML parse error for %s: %s", source, exc)
            return []

        now = time.time()
        entries: list[ET.Element] = []
        root_name = _local_tag(root.tag)
        if root_name == "feed":
            # Atom feed
            entries = [el for el in root if _local_tag(el.tag) == "entry"]
        else:
            # RSS 2.0 / RDF
            for elem in root.iter():
                if _local_tag(elem.tag) in ("item", "entry"):
                    entries.append(elem)

        items: list[NewsItem] = []
        for entry in entries:
            title_raw = ""
            summary_raw = ""
            link_raw = ""
            pub_raw = ""

            for child in entry:
                tag = _local_tag(child.tag)
                text = (child.text or "").strip()
                if tag == "title" and not title_raw:
                    title_raw = text
                elif tag in ("description", "summary", "encoded") and not summary_raw:
                    summary_raw = text
                elif tag == "content" and not summary_raw:
                    summary_raw = text
                elif tag == "link" and not link_raw:
                    href = child.attrib.get("href")
                    link_raw = (href or text).strip()
                elif tag in ("pubdate", "published", "updated", "date") and not pub_raw:
                    pub_raw = text

            title = _clean_html(title_raw)
            if not title or len(title) < 4:
                continue

            summary = _clean_html(summary_raw)
            if summary == title:
                summary = ""
            elif len(summary) > 360:
                summary = summary[:357].rstrip() + "..."

            published_at = _parse_datetime(pub_raw, now)
            article = self.analyze_article(
                title=title,
                summary=summary,
                source=source,
                url=link_raw or "",
                published_at=published_at,
            )
            items.append(article)

        return items

    def analyze_article(
        self,
        title: str,
        summary: str = "",
        source: str = "Wire",
        url: str = "",
        published_at: float | None = None,
    ) -> NewsItem:
        """Tag symbols, compute domain-calibrated NLP sentiment, category, and impact."""
        ts = published_at if published_at is not None else time.time()
        symbols = self.match_symbols(title, summary)
        score, confidence, matched_terms = self.score_text(title, summary, source)
        category = self.classify_category(title, summary)
        impact = self.classify_impact(title, summary, score, category)

        return NewsItem(
            id=_title_hash(title),
            title=title,
            summary=summary,
            source=source,
            url=url,
            published_at=ts,
            symbols=symbols,
            sentiment_score=round(score, 4),
            confidence=round(confidence, 4),
            impact=impact,
            category=category,
            matched_terms=matched_terms[:12],
        )

    def match_symbols(self, title: str, summary: str = "") -> list[str]:
        """Match universe symbols via keywords, $TICKER, and broad macro mapping."""
        full_text = f"{title} {summary}".strip()
        matched: list[str] = []

        for spec in UNIVERSE:
            patterns = self._symbol_patterns[spec.symbol]
            for pat, _ in patterns:
                if pat.search(full_text):
                    matched.append(spec.symbol)
                    break

        # Broad macro news impacts both SPY and BTC-USD
        is_macro = any(pat.search(full_text) for pat in self._macro_patterns)
        if is_macro:
            for macro_sym in ("SPY", "BTC-USD"):
                if macro_sym not in matched:
                    matched.append(macro_sym)

        return matched

    def _score_segment(self, text: str) -> tuple[float, list[str], int]:
        """Score a single text segment (title or summary) with negation and intensifier windows."""
        if not text:
            return 0.0, [], 0

        lower = text.lower()
        total_score = 0.0
        matched_terms: list[str] = []
        match_count = 0

        # Track character spans consumed by multi-word phrases so single words don't double-count
        consumed_spans: list[tuple[int, int]] = []

        def _is_negated_before(char_idx: int) -> bool:
            prefix = lower[max(0, char_idx - 40) : char_idx]
            prev_tokens = _TOKEN_RE.findall(prefix)[-3:]
            if not prev_tokens:
                return False
            for tok in prev_tokens:
                if tok in NEGATION_WORDS:
                    return True
            for i in range(len(prev_tokens) - 1):
                if (prev_tokens[i], prev_tokens[i + 1]) in NEGATION_BIGRAMS:
                    return True
            return False

        def _is_negated_after(char_idx: int) -> bool:
            suffix = lower[char_idx : min(len(lower), char_idx + 24)]
            next_tokens = _TOKEN_RE.findall(suffix)[:2]
            if not next_tokens:
                return False
            return next_tokens[0] in {
                "ease",
                "eases",
                "eased",
                "easing",
                "fade",
                "fades",
                "faded",
                "abate",
                "abates",
                "recede",
                "recedes",
                "subside",
                "subsides",
                "fails",
                "failed",
                "failing",
                "stalls",
                "stalled",
                "fizzles",
            }

        def _intensifier_mult_before(char_idx: int) -> float:
            prefix = lower[max(0, char_idx - 35) : char_idx]
            prev_tokens = _TOKEN_RE.findall(prefix)[-2:]
            mult = 1.0
            for tok in prev_tokens:
                if tok in INTENSIFIERS:
                    mult *= INTENSIFIERS[tok]
            return max(0.65, min(1.5, mult))

        # 1. Multi-word phrases
        for phrase, weight, pat in self._sorted_phrases:
            for m in pat.finditer(lower):
                start, end = m.span()
                if any(not (end <= s or start >= e) for s, e in consumed_spans):
                    continue
                consumed_spans.append((start, end))
                val = weight * _intensifier_mult_before(start)
                if _is_negated_before(start) or _is_negated_after(end):
                    val = -val * 0.85
                    matched_terms.append(f"NOT:{phrase}")
                else:
                    matched_terms.append(phrase)
                total_score += val
                match_count += 1

        # 2. Single-word lexicon
        tokens_with_spans = [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(lower)]
        for idx, (tok, start, end) in enumerate(tokens_with_spans):
            if any(not (end <= s or start >= e) for s, e in consumed_spans):
                continue
            weight = WORD_LEXICON.get(tok)
            if weight is None:
                continue

            # Check 1-3 word preceding context for negation
            prev_words = [tokens_with_spans[j][0] for j in range(max(0, idx - 3), idx)]
            negated = any(w in NEGATION_WORDS for w in prev_words)
            if not negated and len(prev_words) >= 2:
                for k in range(len(prev_words) - 1):
                    if (prev_words[k], prev_words[k + 1]) in NEGATION_BIGRAMS:
                        negated = True
                        break

            # Also check immediately following negation cues like "rally fails to hold" or "inflation fears ease"
            next_words = [tokens_with_spans[j][0] for j in range(idx + 1, min(len(tokens_with_spans), idx + 3))]
            if not negated and next_words:
                if next_words[0] in {"fails", "failed", "failing", "ease", "eases", "eased", "easing", "fades", "faded", "abates"}:
                    negated = True

            # Check intensifiers in 1-2 surrounding words
            mult = 1.0
            for w in prev_words[-2:]:
                if w in INTENSIFIERS and w != tok:
                    mult *= INTENSIFIERS[w]
            if next_words and next_words[0] in INTENSIFIERS and next_words[0] != tok:
                mult *= INTENSIFIERS[next_words[0]]
            mult = max(0.65, min(1.5, mult))

            val = weight * mult
            if negated:
                val = -val * 0.85
                matched_terms.append(f"NOT:{tok}")
            else:
                matched_terms.append(tok)

            total_score += val
            match_count += 1

        return total_score, matched_terms, match_count

    def score_text(
        self,
        title: str,
        summary: str = "",
        source: str = "Wire",
    ) -> tuple[float, float, list[str]]:
        """Score title + summary into (sentiment_score [-1, 1], confidence [0, 1], matched_terms)."""
        title_raw, title_terms, title_hits = self._score_segment(title)
        sum_raw, sum_terms, sum_hits = self._score_segment(summary)

        credibility = SOURCE_CREDIBILITY.get(source, 1.0)
        combined_raw = (title_raw + 0.55 * sum_raw) * credibility

        # Smooth nonlinear compression into [-1.0, +1.0]
        score = math.tanh(combined_raw * 0.85)
        score = max(-1.0, min(1.0, score))

        total_hits = title_hits + sum_hits
        if total_hits == 0:
            confidence = 0.25
        else:
            base_conf = 0.48 + 0.14 * min(title_hits, 3) + 0.06 * min(sum_hits, 3)
            confidence = min(0.98, base_conf * (0.9 + 0.1 * credibility))

        # Deduplicate matched terms preserving order
        seen: set[str] = set()
        terms: list[str] = []
        for t in title_terms + sum_terms:
            if t not in seen:
                seen.add(t)
                terms.append(t)

        return score, confidence, terms

    @staticmethod
    def classify_category(title: str, summary: str = "") -> NewsCategory:
        text = f"{title} {summary}".lower()
        if any(
            re.search(rf"(?<!\w){re.escape(k)}(?!\w)", text)
            for k in ("hack", "hacked", "exploit", "breach", "stolen", "drained", "rug pull", "ransomware", "vulnerability")
        ):
            return "SECURITY"
        if any(
            re.search(rf"(?<!\w){re.escape(k)}(?!\w)", text)
            for k in ("sec", "cftc", "lawsuit", "sued", "sues", "indicted", "regulatory", "regulation", "antitrust", "crackdown", "sanctions", "doj", "ban", "banned")
        ):
            return "REGULATORY"
        if any(
            re.search(rf"(?<!\w){re.escape(k)}(?!\w)", text)
            for k in ("etf", "inflow", "inflows", "outflow", "outflows", "ibit", "fbtc", "gbtc", "blackrock", "grayscale", "fund flows")
        ):
            return "ETF_FLOW"
        if any(
            re.search(rf"(?<!\w){re.escape(k)}(?!\w)", text)
            for k in ("earnings", "revenue", "eps", "guidance", "quarterly", "q1", "q2", "q3", "q4", "fiscal", "profit", "buyback", "dividend")
        ):
            return "EARNINGS"
        if any(
            re.search(rf"(?<!\w){re.escape(k)}(?!\w)", text)
            for k in MACRO_KEYWORDS
        ):
            return "MACRO"
        if any(
            re.search(rf"(?<!\w){re.escape(k)}(?!\w)", text)
            for k in ("rally", "selloff", "sell-off", "surge", "plunge", "crash", "bull", "bear", "all-time high", "breakout", "liquidation", "short squeeze", "whale", "price", "stocks", "crypto")
        ):
            return "MARKET"
        return "GENERAL"

    @staticmethod
    def classify_impact(
        title: str,
        summary: str,
        sentiment_score: float,
        category: NewsCategory,
    ) -> ImpactTier:
        text = f"{title} {summary}".lower()
        abs_score = abs(sentiment_score)
        has_catalyst = any(
            re.search(rf"(?<!\w){re.escape(k)}(?!\w)", text)
            for k in HIGH_IMPACT_CATALYSTS
        )

        if abs_score >= 0.45:
            return "HIGH"
        if has_catalyst and (abs_score >= 0.25 or category in ("SECURITY", "REGULATORY", "ETF_FLOW", "MACRO")):
            return "HIGH"
        if abs_score >= 0.20 or category in ("EARNINGS", "REGULATORY", "ETF_FLOW", "MACRO", "SECURITY"):
            return "MEDIUM"
        return "LOW"

    def _recompute_sentiments(self, now: float) -> None:
        """Compute time-decayed SymbolSentiment (half-life = 4h) and momentum (<3h vs 3h-24h)."""
        impact_weights: dict[ImpactTier, float] = {"HIGH": 1.5, "MEDIUM": 1.0, "LOW": 0.65}
        ln2 = math.log(2.0)

        by_symbol: dict[str, list[NewsItem]] = {spec.symbol: [] for spec in UNIVERSE}
        for item in self._ordered_articles:
            for sym in item.symbols:
                if sym in by_symbol:
                    by_symbol[sym].append(item)

        new_sentiments: dict[str, SymbolSentiment] = {}
        for spec in UNIVERSE:
            sym = spec.symbol
            items = by_symbol[sym]
            if not items:
                new_sentiments[sym] = SymbolSentiment(symbol=sym, updated_at=now)
                continue

            w_sum = 0.0
            score_num = 0.0
            recent_w = 0.0
            recent_num = 0.0
            older_w = 0.0
            older_num = 0.0
            high_impact_count = 0

            for item in items:
                age_hours = max(0.0, (now - item.published_at) / 3600.0)
                decay = math.exp(-ln2 * age_hours / self.HALF_LIFE_HOURS)
                w = decay * max(0.2, item.confidence) * impact_weights.get(item.impact, 1.0)
                w_sum += w
                score_num += w * item.sentiment_score

                if item.impact == "HIGH":
                    high_impact_count += 1

                if age_hours < 3.0:
                    rw = max(0.2, item.confidence) * impact_weights.get(item.impact, 1.0)
                    recent_w += rw
                    recent_num += rw * item.sentiment_score
                elif age_hours <= 24.0:
                    ow = max(0.2, item.confidence) * impact_weights.get(item.impact, 1.0)
                    older_w += ow
                    older_num += ow * item.sentiment_score

            agg_score = max(-1.0, min(1.0, score_num / w_sum)) if w_sum > 0 else 0.0

            if recent_w > 0 and older_w > 0:
                momentum = (recent_num / recent_w) - (older_num / older_w)
            elif recent_w > 0:
                momentum = (recent_num / recent_w) * 0.5
            elif older_w > 0:
                momentum = -(older_num / older_w) * 0.25
            else:
                momentum = 0.0
            momentum = max(-1.0, min(1.0, momentum))

            new_sentiments[sym] = SymbolSentiment(
                symbol=sym,
                score=round(agg_score, 4),
                momentum=round(momentum, 4),
                article_count=len(items),
                high_impact_count=high_impact_count,
                latest_headline=items[0].title,
                updated_at=now,
            )

        self._sentiments = new_sentiments

    def get_news(self, symbol: str | None = None, limit: int = 80) -> list[NewsItem]:
        """Return newest-first news articles, optionally filtered by symbol."""
        if symbol is None:
            return list(self._ordered_articles[:limit])
        filtered = [item for item in self._ordered_articles if symbol in item.symbols]
        return filtered[:limit]

    def get_symbol_sentiment(self, symbol: str) -> SymbolSentiment:
        return self._sentiments.get(symbol, SymbolSentiment(symbol=symbol))

    def get_all_sentiments(self) -> dict[str, SymbolSentiment]:
        return dict(self._sentiments)
