"""All-Seeing Eye Omniscience Radar — 10,338-Stock SEC Entity Scanner & Causal Supply-Chain Reasoner.

Scans global breaking financial & sector news against the full official U.S. SEC EDGAR
directory (~10,338 publicly traded companies), performs 2nd-order causal theme & supply-chain
ripple reasoning (plus optional free-form LLM discovery via Ollama/Gemini/OpenAI validated
strictly against the SEC directory), verifies live market reality via Yahoo Finance, and
records Theme -> Causal Ripple -> Symbol links in the Temporal Knowledge Graph.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from typing import Any

import httpx

from backend.ai.llm_strategist import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENAI_MODEL,
    LLMStrategist,
    _extract_json_object,
)
from backend.ai.memory_graph import TemporalMemoryGraph
from backend.config import SEC_USER_AGENT, SYMBOL_MAP
from backend.models import NewsItem

logger = logging.getLogger("meridian.ai.omniscience")

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
BROWSER_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 MeridianOmniscience/2.0"

# Strict English / financial acronym blocklist so plain text never false-matches SEC tickers
TICKER_STOPWORDS: set[str] = {
    "A", "I", "AI", "US", "UK", "EU", "IT", "IN", "ON", "AT", "TO", "BY", "OR", "OF", "AS",
    "BE", "DO", "GO", "HE", "IF", "IS", "ME", "MY", "NO", "SO", "UP", "WE", "AN", "AM",
    "ALL", "ARE", "NOW", "CEO", "CFO", "CTO", "COO", "USA", "FED", "ETF", "SEC", "GDP",
    "CPI", "PPI", "IPO", "FOMC", "NEW", "BIG", "TOP", "LOW", "HIGH", "NEXT", "OPEN", "BEST",
    "TRUE", "REAL", "FAST", "PLAY", "LOVE", "HOPE", "GOOD", "FREE", "CASH", "COST", "RATE",
    "BOND", "FUND", "TECH", "DATA", "AUTO", "LIFE", "MIND", "SOUL", "WORK", "TEAM", "HOME",
    "CARE", "SAFE", "GOLD", "LIVE", "EVER", "PLUS", "MORE", "LESS", "JUST", "BACK", "DOWN",
    "TURN", "STEP", "MOVE", "GAIN", "LOSS", "RISK", "BEAT", "MISS", "HOLD", "SELL", "CALL",
    "PUTS", "LONG", "SHRT", "BULL", "BEAR", "FOR", "THE", "AND", "BUT", "NOT", "YOU", "OUR",
    "OUT", "CAN", "HAS", "WAS", "WILL", "WITH", "FROM", "THAT", "THIS", "HAVE", "BEEN",
    "SAID", "SAYS", "OVER", "INTO", "YEAR", "WEEK", "DAYS", "NYSE", "NASDAQ", "DOW", "SP",
    "USD", "EUR", "GBP", "JPY", "CNY", "BTC", "ETH", "SOL", "LINK", "XRP", "AVAX", "DOGE",
    "FDA", "DOD", "DOE", "IRS", "IMF", "OPEC", "NATO", "WHO", "ESG", "YOY", "QOQ", "TTM",
    "EPS", "PE", "ROE", "ROI", "NAV", "AUM", "API", "GPU", "CPU", "LLM", "AGI", "EV", "EVS",
    "CAR", "CARS", "OIL", "GAS", "WAR", "TAX", "DEBT", "BANK", "CHIP", "DRUG", "LOAN",
    "TIME", "PLAN", "VIEW", "NEWS", "POST", "WIRE", "SHOW", "CASE", "DEAL", "SIGN", "PART",
    "FORM", "LINE", "SIDE", "HEAD", "HAND", "EYES", "FACE", "FACT", "IDEA", "NAME", "NOTE",
    "RATE", "RULE", "SIZE", "TEST", "TYPE", "UNIT", "ZONE", "HUGE", "NEAR", "DROP", "RISE",
    "JUMP", "FALL", "SOAR", "SLIP", "STAY", "LOOK", "FIND", "MAKE", "TAKE", "GIVE", "KEEP",
    "WANT", "NEED", "SEEM", "FEEL", "HELP", "TALK", "TELL", "MEAN", "KNOW", "WAIT", "STOP",
    "GROW", "LEAD", "READ", "SENT", "PAID", "SOLD", "BOUGHT", "HELD", "MADE", "CAME", "WENT",
    "VERY", "MUCH", "MANY", "SOME", "EACH", "MOST", "BOTH", "SUCH", "ONLY", "EVEN", "ALSO",
    "WELL", "HERE", "WHEN", "WHAT", "WHO", "WHY", "HOW", "THAN", "THEN", "THEM", "THEY",
    "WERE", "DOES", "DONE", "ZERO", "ONE", "TWO", "FIVE", "TEN", "CNBC", "WSJ", "FT", "NYT",
}

GENERIC_NAME_STOPWORDS: set[str] = {
    "apple", "amazon", "alphabet", "target", "united", "american", "national", "first",
    "global", "digital", "capital", "energy", "health", "financial", "markets", "general",
    "standard", "pacific", "atlantic", "western", "eastern", "southern", "northern",
    "federal", "public", "private", "premier", "select", "prime", "royal", "imperial",
    "summit", "beacon", "horizon", "frontier", "pioneer", "vanguard", "fidelity", "black",
    "stone", "silver", "golden", "crystal", "diamond", "crown", "eagle", "liberty",
    "freedom", "heritage", "legacy", "vision", "focus", "spark", "pulse", "nexus", "alpha",
    "omega", "delta", "sigma", "prime", "block", "square", "stripe", "match", "compass",
    "quest", "stride", "shift", "surge", "bloom", "light", "bright", "clear", "smart",
    "fresh", "green", "clean", "power", "solar", "water", "earth", "ocean", "space",
    "cloud", "cyber", "micro", "macro", "super", "hyper", "ultra", "quantum", "matrix",
    "vector", "vertex", "oracle", "apollo", "atlas", "titan", "aurora", "helix", "genesis",
}

CORP_SUFFIX_RE = re.compile(
    r"\b(inc\.?|incorporated|corp\.?|corporation|co\.?|company|holdings?|ltd\.?|limited|"
    r"plc|n\.?v\.?|s\.?a\.?|ag|se|llc|lp|l\.p\.|group|technologies|technology|systems|"
    r"solutions|international|enterprises?|industries|partners?|trust|bancorp|financial|"
    r"class\s+[a-z]|common\s+stock|ordinary\s+shares?|depositary\s+shares?|adr)\b",
    flags=re.IGNORECASE,
)

# 12 Institutional Causal Supply-Chain & Second-Order Ripple Themes
CAUSAL_THEMES: list[dict[str, Any]] = [
    {
        "id": "ai_datacenter_cooling",
        "name": "AI Data Center, Neoclouds & Cooling",
        "polarity": "SENTIMENT_ALIGNED",
        "triggers": [
            "data center", "datacenter", "neocloud", "hyperscaler", "ai capex",
            "ai infrastructure", "blackwell", "ai chip", "liquid cooling", "ai server",
            "gpu cluster", "custom silicon", "xpu", "800g", "hbm", "ai boom", "ai spend",
        ],
        "mechanism": "Hyperscaler AI cluster buildouts create severe thermal, rack-power, optical-interconnect, and HBM memory bottlenecks",
        "beneficiaries": [
            {"symbol": "VRT", "order": 2, "role": "Liquid cooling & thermal racks", "thesis": "2nd-order thermal & power distribution bottleneck winner for high-density AI racks"},
            {"symbol": "CLS", "order": 2, "role": "Hyperscaler custom AI switches/servers", "thesis": "Under-the-radar ODM building custom hyperscaler AI Ethernet switches and servers"},
            {"symbol": "MOD", "order": 2, "role": "Data center thermal management", "thesis": "Mid-cap liquid-cooling & chiller supplier riding hyperscaler thermal retrofit wave"},
            {"symbol": "ANET", "order": 2, "role": "AI Ethernet switching fabric", "thesis": "High-speed backend Ethernet networking beneficiary as AI clusters scale past 100k GPUs"},
            {"symbol": "COHR", "order": 2, "role": "800G/1.6T optical transceivers", "thesis": "Photonics & optical transceiver supplier essential for inter-rack AI bandwidth"},
            {"symbol": "MU", "order": 2, "role": "HBM3E high-bandwidth AI memory", "thesis": "High-margin HBM memory supply constraint beneficiary tied directly to GPU shipments"},
            {"symbol": "AVGO", "order": 1, "role": "Custom AI ASICs & networking", "thesis": "Primary hyperscaler custom XPU ASIC and Tomahawk switching silicon supplier"},
            {"symbol": "CRDO", "order": 2, "role": "Active electrical cables (AEC)", "thesis": "High-growth interconnect specialist solving copper-to-optical AI rack cabling"},
        ],
    },
    {
        "id": "nuclear_grid_power",
        "name": "Nuclear Power & Grid Bottleneck",
        "polarity": "BULLISH_ON_TRIGGER",
        "triggers": [
            "nuclear", "smr", "uranium", "power grid", "electricity demand", "grid bottleneck",
            "power purchase", "data center power", "gas turbine", "blackout", "utility capex",
        ],
        "mechanism": "24/7 baseload electricity demand from AI data centers & electrification tightens nuclear generation, uranium supply, and grid transformers",
        "beneficiaries": [
            {"symbol": "CEG", "order": 2, "role": "Carbon-free nuclear baseload", "thesis": "Largest US nuclear fleet capturing premium long-term hyperscaler PPA pricing"},
            {"symbol": "VST", "order": 2, "role": "Independent power & nuclear/gas", "thesis": "Merchant power producer leveraged to rising wholesale capacity prices"},
            {"symbol": "GEV", "order": 2, "role": "Grid equipment & gas turbines", "thesis": "Backlog leader in heavy-duty gas turbines and high-voltage grid transformers"},
            {"symbol": "CCJ", "order": 2, "role": "Uranium fuel supply", "thesis": "Tier-1 western uranium producer benefiting from multi-year reactor contracting"},
            {"symbol": "PWR", "order": 2, "role": "High-voltage grid construction", "thesis": "Specialty contractor executing multi-year transmission line and substation buildouts"},
            {"symbol": "OKLO", "order": 2, "role": "Next-gen SMR reactors", "thesis": "High-beta small modular reactor play tied to direct data center power agreements"},
        ],
    },
    {
        "id": "semi_equipment",
        "name": "Semiconductor Equipment & Packaging",
        "polarity": "SENTIMENT_ALIGNED",
        "triggers": [
            "wafer fab", "foundry", "lithography", "euv", "cowos", "advanced packaging",
            "chipmaking", "semiconductor equipment", "fab expansion", "tsmc", "chips act",
        ],
        "mechanism": "Leading-edge 2nm/3nm foundry and CoWoS packaging expansions flow directly into lithography, metrology, and etch toolmakers",
        "beneficiaries": [
            {"symbol": "ONTO", "order": 2, "role": "Advanced packaging metrology", "thesis": "Specialized inspection & metrology toolmaker critical to CoWoS/HBM yield"},
            {"symbol": "KLAC", "order": 2, "role": "Process control & wafer inspection", "thesis": "Highest-margin inspection monopoly as sub-2nm defect complexity rises"},
            {"symbol": "LRCX", "order": 2, "role": "Etch & deposition equipment", "thesis": "Memory & gate-all-around etch leader leveraged to HBM wafer starts"},
            {"symbol": "AMAT", "order": 2, "role": "Materials engineering tools", "thesis": "Broadest foundry/packaging equipment exposure to global fab capex"},
            {"symbol": "ASML", "order": 1, "role": "EUV lithography monopoly", "thesis": "Sole global supplier of EUV/High-NA lithography systems for leading-edge nodes"},
        ],
    },
    {
        "id": "defense_drones_space",
        "name": "Defense Tech, Drones & Space Economy",
        "polarity": "BULLISH_ON_TRIGGER",
        "triggers": [
            "defense contract", "pentagon", "drone", "autonomous drone", "missile", "nato",
            "defense spending", "satellite", "launch", "space", "aerospace", "military",
        ],
        "mechanism": "Modern asymmetric warfare and orbital communications shift defense budgets toward autonomous drones, AI command software, and small-lift launch",
        "beneficiaries": [
            {"symbol": "RKLB", "order": 2, "role": "Small/medium orbital launch & spacecraft", "thesis": "Second-largest US commercial launch provider scaling Neutron & space systems"},
            {"symbol": "AVAV", "order": 2, "role": "Loitering munitions & tactical drones", "thesis": "Pure-play autonomous drone supplier with surging DoD & allied backlog"},
            {"symbol": "KTOS", "order": 2, "role": "Unmanned combat aerial drones", "thesis": "Low-cost jet-powered tactical drone & hypersonic defense contractor"},
            {"symbol": "PLTR", "order": 1, "role": "AI battlefield & enterprise OS", "thesis": "Primary defense AI decision software platform expanding commercial AIP"},
            {"symbol": "ASTS", "order": 2, "role": "Direct-to-cell satellite network", "thesis": "Space-based cellular broadband pioneer backed by tier-1 telecom carriers"},
        ],
    },
    {
        "id": "glp1_biotech_medtech",
        "name": "GLP-1, Biotech FDA & Precision MedTech",
        "polarity": "SENTIMENT_ALIGNED",
        "triggers": [
            "fda approval", "clinical trial", "glp-1", "weight loss", "obesity drug",
            "phase 3", "biotech", "gene editing", "surgical robot", "breakthrough therapy",
        ],
        "mechanism": "Breakthrough FDA approvals and GLP-1 adoption drive asymmetric re-ratings across clinical-stage challengers and surgical automation",
        "beneficiaries": [
            {"symbol": "VKTX", "order": 2, "role": "Next-gen oral/injectable GLP-1", "thesis": "Mid-cap clinical GLP-1/GIP challenger with strategic pharma M&A optionality"},
            {"symbol": "HIMS", "order": 2, "role": "Direct-to-consumer telehealth", "thesis": "High-growth consumer telehealth platform monetizing personalized wellness & GLP-1"},
            {"symbol": "ISRG", "order": 2, "role": "Robotic-assisted surgery", "thesis": "Installed-base surgical robotics leader with recurring instrument revenue"},
            {"symbol": "LLY", "order": 1, "role": "GLP-1 & Alzheimer's leader", "thesis": "Dominant metabolic franchise expanding global manufacturing capacity"},
            {"symbol": "VRTX", "order": 2, "role": "Non-opioid pain & gene therapy", "thesis": "High-margin specialty biotech diversifying beyond cystic fibrosis monopoly"},
        ],
    },
    {
        "id": "cybersecurity_zerotrust",
        "name": "Cybersecurity & Enterprise Zero-Trust",
        "polarity": "BULLISH_ON_TRIGGER",
        "triggers": [
            "cyberattack", "ransomware", "data breach", "zero trust", "cybersecurity",
            "hack", "exploit", "state-sponsored", "endpoint security", "cloud security",
        ],
        "mechanism": "High-profile enterprise breaches and AI-accelerated attacks force non-discretionary CISO security consolidation budgets",
        "beneficiaries": [
            {"symbol": "CRWD", "order": 1, "role": "Cloud-native endpoint & SIEM", "thesis": "Platform consolidation leader benefiting from incident-response urgency"},
            {"symbol": "PANW", "order": 1, "role": "Platformized network/cloud security", "thesis": "Enterprise firewall & SASE platformization beneficiary"},
            {"symbol": "ZS", "order": 2, "role": "Zero-trust cloud exchange", "thesis": "Pure-play zero-trust network architecture replacing legacy VPNs"},
            {"symbol": "NET", "order": 2, "role": "Edge security & AI inference", "thesis": "Global edge network protecting APIs while monetizing serverless AI"},
            {"symbol": "S", "order": 2, "role": "Autonomous AI endpoint defense", "thesis": "Under-valued mid-cap endpoint & cloud security challenger gaining share"},
        ],
    },
    {
        "id": "quantum_photonics",
        "name": "Quantum Computing & Photonics",
        "polarity": "SENTIMENT_ALIGNED",
        "triggers": [
            "quantum computing", "qubit", "quantum chip", "error correction", "photonics",
            "laser optical", "willow", "quantum breakthrough",
        ],
        "mechanism": "Milestones in quantum error correction trigger speculative and institutional flows into trapped-ion, superconducting, and photonics specialists",
        "beneficiaries": [
            {"symbol": "IONQ", "order": 2, "role": "Trapped-ion quantum systems", "thesis": "Leading pure-play commercial quantum computing hardware & cloud provider"},
            {"symbol": "RGTI", "order": 2, "role": "Superconducting quantum chips", "thesis": "High-beta full-stack superconducting quantum processor pure play"},
            {"symbol": "COHR", "order": 2, "role": "Optical lasers & photonics", "thesis": "Picks-and-shovels laser and photonics backbone across quantum and AI"},
            {"symbol": "LITE", "order": 2, "role": "High-power optical components", "thesis": "Optical laser & datacomm supplier leveraged to next-gen photonics"},
        ],
    },
    {
        "id": "physical_ai_robotics",
        "name": "Physical AI & Warehouse Automation",
        "polarity": "SENTIMENT_ALIGNED",
        "triggers": [
            "humanoid", "robotics", "warehouse automation", "autonomous vehicle", "robotaxi",
            "physical ai", "factory automation", "machine vision", "lidar",
        ],
        "mechanism": "Labor shortages and foundation vision-action models accelerate industrial, logistics, and autonomous mobility deployment",
        "beneficiaries": [
            {"symbol": "SYM", "order": 2, "role": "AI warehouse robotics", "thesis": "Autonomous supply-chain robotics leader with multi-billion retail backlog"},
            {"symbol": "TER", "order": 2, "role": "Collaborative robots & chip test", "thesis": "Dual catalyst in Universal Robots cobots and AI semiconductor test equipment"},
            {"symbol": "CGNX", "order": 2, "role": "Industrial machine vision", "thesis": "High-margin vision sensors enabling factory & logistics automation"},
            {"symbol": "AUR", "order": 2, "role": "Autonomous freight trucking", "thesis": "Pure-play commercial self-driving highway freight network"},
        ],
    },
    {
        "id": "copper_minerals_gold",
        "name": "Copper, Gold & Critical Minerals",
        "polarity": "SENTIMENT_ALIGNED",
        "triggers": [
            "copper", "gold surge", "gold record", "rare earth", "lithium", "critical minerals",
            "mining", "commodity supercycle", "silver", "metal shortage",
        ],
        "mechanism": "Grid electrification, AI data center cabling, and central-bank reserve diversification tighten mined copper, gold, and rare-earth supply",
        "beneficiaries": [
            {"symbol": "FCX", "order": 2, "role": "Global copper & gold miner", "thesis": "Premier liquid proxy for structural electrification copper deficits"},
            {"symbol": "MP", "order": 2, "role": "Western rare earth supply", "thesis": "Only scaled US rare-earth mining and magnet supply-chain asset"},
            {"symbol": "AEM", "order": 2, "role": "Tier-1 low-cost gold producer", "thesis": "High-margin gold miner in safe jurisdictions capturing bullion upside"},
            {"symbol": "SCCO", "order": 2, "role": "Low-cost copper reserves", "thesis": "Industry-leading copper reserve life and operating margins"},
        ],
    },
    {
        "id": "fed_rates_fintech",
        "name": "Fed Rate Cycle, Private Credit & FinTech",
        "polarity": "SENTIMENT_ALIGNED",
        "triggers": [
            "rate cut", "federal reserve", "powell", "cpi", "inflation", "treasury yield",
            "yield curve", "private credit", "m&a rebound", "ipo market", "fintech",
        ],
        "mechanism": "Rate-cut expectations and steeper yield curves revive capital markets, M&A advisory, retail brokerage activity, and housing turnover",
        "beneficiaries": [
            {"symbol": "KKR", "order": 2, "role": "Alternative asset & private credit", "thesis": "Fee-related earnings compounder benefiting from M&A and credit inflows"},
            {"symbol": "HOOD", "order": 2, "role": "Retail equities & crypto brokerage", "thesis": "High operating-leverage retail trading & asset-gathering beneficiary"},
            {"symbol": "SOFI", "order": 2, "role": "Digital banking & lending", "thesis": "Rate-sensitive refinancing and digital consumer fintech growth play"},
            {"symbol": "GS", "order": 1, "role": "Investment banking & M&A", "thesis": "Direct beneficiary of IPO/M&A dealmaking recovery and trading volatility"},
            {"symbol": "DHI", "order": 2, "role": "US homebuilding leader", "thesis": "Mortgage-rate drop beneficiary addressing structural US housing undersupply"},
        ],
    },
    {
        "id": "energy_lng_shipping",
        "name": "Oil Shock, LNG & Maritime Shipping",
        "polarity": "BULLISH_ON_TRIGGER",
        "triggers": [
            "crude oil", "opec", "lng", "natural gas", "tanker", "red sea", "strait of hormuz",
            "shipping rates", "freight", "oil surge", "pipeline",
        ],
        "mechanism": "Geopolitical chokepoints and European/Asian LNG demand lift energy producers, US liquefaction exporters, and maritime freight rates",
        "beneficiaries": [
            {"symbol": "LNG", "order": 2, "role": "US LNG liquefaction export", "thesis": "Dominant US liquefied natural gas exporter capturing global gas spreads"},
            {"symbol": "SLB", "order": 2, "role": "Offshore oilfield services", "thesis": "Global international/offshore drilling capex cycle beneficiary"},
            {"symbol": "FRO", "order": 2, "role": "Crude tanker shipping", "thesis": "Spot VLCC tanker operator leveraged to longer geopolitical tonne-mile routes"},
            {"symbol": "OXY", "order": 2, "role": "Permian & carbon capture", "thesis": "High-beta US shale & direct-air-capture energy producer"},
        ],
    },
    {
        "id": "reshoring_infrastructure",
        "name": "US Reshoring, Tariffs & Industrial Capex",
        "polarity": "BULLISH_ON_TRIGGER",
        "triggers": [
            "tariff", "reshoring", "onshoring", "manufacturing", "infrastructure",
            "construction", "steel", "domestic supply chain", "industrial capex",
        ],
        "mechanism": "Tariff walls and domestic factory reshoring drive multi-year US heavy equipment rental, aggregates, and domestic steel demand",
        "beneficiaries": [
            {"symbol": "URI", "order": 2, "role": "Heavy equipment rental leader", "thesis": "Scale leader supplying mega-project factory, data center, and road builds"},
            {"symbol": "VMC", "order": 2, "role": "US construction aggregates", "thesis": "Irreplaceable local quarry pricing power tied to US infrastructure spend"},
            {"symbol": "STLD", "order": 2, "role": "Domestic EAF steelmaker", "thesis": "Low-cost US mini-mill steel producer protected by tariff barriers"},
            {"symbol": "CAT", "order": 1, "role": "Heavy machinery & power gen", "thesis": "Global construction, mining, and backup data-center generator leader"},
        ],
    },
]


def _clean_company_name(raw_name: str) -> str:
    cleaned = CORP_SUFFIX_RE.sub(" ", raw_name or "")
    cleaned = re.sub(r"[^a-zA-Z0-9\s&'-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


class OmniscienceRadar:
    """All-Seeing Eye discovery engine scanning 10,338+ SEC stocks and 12 causal supply-chain themes."""

    SEC_TTL_S = 12 * 3600.0

    def __init__(self) -> None:
        self._sec_client = httpx.AsyncClient(
            timeout=12.0,
            headers={"User-Agent": SEC_USER_AGENT, "Accept": "application/json"},
            follow_redirects=True,
        )
        self._yahoo_client = httpx.AsyncClient(
            timeout=8.0,
            headers={"User-Agent": BROWSER_UA, "Accept": "application/json"},
            follow_redirects=True,
        )
        self._sec_lock = asyncio.Lock()
        self._sec_loaded_at: float = 0.0
        self.ticker_to_company: dict[str, dict[str, str]] = {}
        self.cik_to_company: dict[str, dict[str, str]] = {}
        self.name_to_ticker: dict[str, str] = {}
        self._phrase_patterns: list[tuple[str, str]] = []
        self._yahoo_sem = asyncio.Semaphore(6)
        self.last_snapshot: dict[str, Any] = {}

    async def close(self) -> None:
        await self._sec_client.aclose()
        await self._yahoo_client.aclose()

    async def ensure_sec_directory(self) -> int:
        """Load and index all ~10,338 official U.S. SEC EDGAR publicly listed companies."""
        now = time.time()
        if self.ticker_to_company and (now - self._sec_loaded_at) < self.SEC_TTL_S:
            return len(self.ticker_to_company)

        async with self._sec_lock:
            now = time.time()
            if self.ticker_to_company and (now - self._sec_loaded_at) < self.SEC_TTL_S:
                return len(self.ticker_to_company)
            try:
                resp = await self._sec_client.get(SEC_TICKERS_URL)
                resp.raise_for_status()
                raw = resp.json()
                t2c: dict[str, dict[str, str]] = {}
                c2c: dict[str, dict[str, str]] = {}
                n2t: dict[str, str] = {}
                for entry in raw.values():
                    ticker = str(entry.get("ticker", "")).strip().upper()
                    title = str(entry.get("title", "")).strip()
                    cik_str = str(entry.get("cik_str", "")).zfill(10)
                    if not ticker or not title:
                        continue
                    info = {"symbol": ticker, "company_name": title, "cik": cik_str}
                    t2c[ticker] = info
                    if cik_str not in c2c:
                        c2c[cik_str] = info
                    cleaned = _clean_company_name(title)
                    if (
                        len(cleaned) >= 5
                        and cleaned not in GENERIC_NAME_STOPWORDS
                        and cleaned not in n2t
                    ):
                        n2t[cleaned] = ticker
                    # Only index a single-word brand alias if it is genuinely distinctive (>= 7 chars, not generic English)
                    tokens = cleaned.split()
                    _GENERIC_FIRST_WORDS = GENERIC_NAME_STOPWORDS | {
                        "reserve", "security", "securities", "community", "commercial", "industrial",
                        "consumer", "exchange", "healthcare", "software", "network", "networks",
                        "communications", "electronics", "automotive", "aerospace", "defense",
                        "petroleum", "resources", "materials", "properties", "banking", "insurance",
                        "investment", "investments", "management", "consulting", "analytics",
                        "research", "entertainment", "retail", "logistics", "transport", "airlines",
                        "shipping", "republic", "citizens", "peoples", "central", "northern",
                        "southern", "eastern", "western", "midwest", "northwest", "southwest",
                        "northeast", "southeast", "heritage", "farmers", "merchants", "bankers",
                        "builders", "partners", "advisors", "alliance", "associated", "consolidated",
                        "continental", "universal", "worldwide", "integrated", "advanced", "applied",
                        "strategic", "innovative", "precision", "essential", "preferred", "superior",
                        "progressive", "complete", "absolute", "dynamic", "quantum", "special",
                    }
                    if (
                        len(tokens) == 1
                        and len(tokens[0]) >= 6
                        and tokens[0] not in _GENERIC_FIRST_WORDS
                        and tokens[0] not in n2t
                    ):
                        n2t[tokens[0]] = ticker
                    elif (
                        len(tokens) == 2
                        and len(tokens[0]) >= 7
                        and tokens[0] not in _GENERIC_FIRST_WORDS
                        and tokens[0] not in n2t
                        and tokens[1] in {"semi", "semiconductor", "semiconductors", "therapeutics", "biosciences", "pharmaceuticals", "micro", "devices", "motors", "robotics", "avionics", "photonics", "labs", "bio"}
                    ):
                        n2t[tokens[0]] = ticker

                self.ticker_to_company = t2c
                self.cik_to_company = c2c
                self.name_to_ticker = n2t
                self._sec_loaded_at = now
                logger.info(
                    "OmniscienceRadar indexed %d official SEC EDGAR public companies (%d CIKs, %d name aliases)",
                    len(t2c),
                    len(c2c),
                    len(n2t),
                )
            except Exception as exc:
                logger.warning("Failed loading SEC company_tickers.json: %s", exc)
            return len(self.ticker_to_company)

    async def resolve_ticker(self, symbol: str) -> dict[str, str] | None:
        await self.ensure_sec_directory()
        sym = symbol.strip().upper()
        if sym in self.ticker_to_company:
            return dict(self.ticker_to_company[sym])
        return None

    async def search_sec_universe(self, query: str, limit: int = 12) -> list[dict[str, str]]:
        """Instant prefix & substring search across all ~10,338 official SEC US stocks."""
        await self.ensure_sec_directory()
        q = (query or "").strip()
        if not q:
            return []
        q_upper = q.upper()
        q_lower = q.lower()
        exact: list[dict[str, str]] = []
        prefix: list[dict[str, str]] = []
        name_hits: list[dict[str, str]] = []

        for tk, info in self.ticker_to_company.items():
            if tk == q_upper:
                exact.append(dict(info))
            elif tk.startswith(q_upper):
                prefix.append(dict(info))
            elif q_lower in info["company_name"].lower():
                name_hits.append(dict(info))

        prefix.sort(key=lambda x: (len(x["symbol"]), x["symbol"]))
        name_hits.sort(key=lambda x: (0 if x["company_name"].lower().startswith(q_lower) else 1, len(x["company_name"])))
        combined = exact + prefix + name_hits
        return combined[: max(1, min(30, int(limit)))]

    def extract_sec_entities(self, text: str) -> list[dict[str, str]]:
        """Extract ANY of the 10,338 SEC-listed companies from raw headline/summary text."""
        if not text or not self.ticker_to_company:
            return []

        found: dict[str, dict[str, str]] = {}

        # 1. Explicit ticker formats: $NVDA, (NASDAQ: CLS), (NYSE: VRT), (AMEX: ...)
        for m in re.finditer(r"(?:\$|(?:\((?:NASDAQ|NYSE|AMEX|NYSE\s+American)\s*:\s*))([A-Z]{1,5})(?:\b|\))", text):
            tk = m.group(1).upper()
            if tk in self.ticker_to_company and tk not in TICKER_STOPWORDS:
                found[tk] = self.ticker_to_company[tk]

        # 2. Parenthetical uppercase ticker like "Celestica (CLS)" or "Vertiv (VRT)"
        for m in re.finditer(r"\(([A-Z]{2,5})\)", text):
            tk = m.group(1).upper()
            if tk in self.ticker_to_company and tk not in TICKER_STOPWORDS:
                found[tk] = self.ticker_to_company[tk]

        # 3. Company name / brand phrase matching across the 10,338 SEC directory
        lower_clean = re.sub(r"[^a-z0-9\s&'-]", " ", text.lower())
        words = lower_clean.split()
        n = len(words)
        for i in range(n):
            # 1-word, 2-word, and 3-word sliding window lookup in O(1) dict time
            for span in (3, 2, 1):
                if i + span > n:
                    continue
                phrase = " ".join(words[i : i + span])
                if len(phrase) < 5 or phrase in GENERIC_NAME_STOPWORDS:
                    continue
                tk = self.name_to_ticker.get(phrase)
                if tk and tk not in found:
                    found[tk] = self.ticker_to_company[tk]
                    break

        return list(found.values())

    async def _fetch_yahoo_quick_quant(self, symbol: str) -> dict[str, Any] | None:
        """Fetch 1-month daily Yahoo Finance bars for rapid quantitative reality verification."""
        url = YAHOO_CHART_URL.format(symbol=symbol)
        async with self._yahoo_sem:
            try:
                resp = await self._yahoo_client.get(
                    url, params={"interval": "1d", "range": "1mo"}
                )
                if resp.status_code != 200:
                    return None
                data = resp.json()
                result = (data.get("chart") or {}).get("result") or []
                if not result:
                    return None
                r0 = result[0]
                meta = r0.get("meta") or {}
                quote = ((r0.get("indicators") or {}).get("quote") or [{}])[0]
                closes_raw = quote.get("close") or []
                vols_raw = quote.get("volume") or []
                closes = [float(c) for c in closes_raw if c is not None and float(c) > 0]
                vols = [float(v) for v in vols_raw if v is not None and float(v) >= 0]
                if len(closes) < 2:
                    return None
                price = float(meta.get("regularMarketPrice") or closes[-1])
                prev_close = float(closes[-2])
                chg_1d = ((price - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
                c_5d = closes[-6] if len(closes) >= 6 else closes[0]
                chg_5d = ((price - c_5d) / c_5d) * 100.0 if c_5d > 0 else 0.0
                c_1m = closes[0]
                chg_1m = ((price - c_1m) / c_1m) * 100.0 if c_1m > 0 else 0.0
                avg_vol = sum(vols[:-1]) / max(len(vols) - 1, 1) if len(vols) > 1 else (vols[-1] if vols else 0.0)
                vol_surge = (vols[-1] / avg_vol) if (vols and avg_vol > 0) else 1.0
                dollar_vol = price * max(avg_vol, vols[-1] if vols else 0.0)
                return {
                    "price": round(price, 2),
                    "change_1d_pct": round(chg_1d, 2),
                    "change_5d_pct": round(chg_5d, 2),
                    "change_1m_pct": round(chg_1m, 2),
                    "volume_surge": round(min(vol_surge, 15.0), 2),
                    "dollar_volume_usd": round(dollar_vol, 2),
                    "is_liquid": bool(price >= 5.0 and dollar_vol >= 5_000_000.0),
                    "market_state": str(meta.get("marketState", "CLOSED")),
                }
            except Exception as exc:
                logger.debug("Quick quant fetch failed for %s: %s", symbol, exc)
                return None

    async def _run_llm_freeform_discovery(
        self,
        news_items: list[NewsItem],
        llm_strategist: LLMStrategist | None,
    ) -> list[dict[str, Any]]:
        """Optional free-form LLM 2nd-order stock connection reasoning validated against 10,338 SEC tickers."""
        if llm_strategist is None or not llm_strategist.is_active or not news_items:
            return []

        provider = llm_strategist.provider_name
        headline_block = "\n".join(
            f"- [{n.source} | sent={n.sentiment_score:+.2f}] {n.title}"
            for n in news_items[:16]
        )
        prompt = (
            "You are an elite hedge-fund macro & supply-chain strategist (the All-Seeing Eye).\n"
            "Analyze these live breaking news headlines and identify up to 4 UNDER-THE-RADAR or 2nd-order US publicly traded stocks "
            "(preferably non-obvious beneficiaries or impacted suppliers/competitors beyond just NVDA/AAPL/TSLA) with strong causal connections.\n"
            'Return STRICT JSON ONLY: {"discoveries": [{"symbol": "VRT", "direction": "LONG", "theme": "AI Cooling", '
            '"causal_chain": "News X -> Bottleneck Y -> Beneficiary Z", "conviction": 78}]}\n\n'
            f"Live Headlines:\n{headline_block}\n"
        )
        try:
            async with httpx.AsyncClient(timeout=5.5) as client:
                if provider == "Gemini":
                    key = os.environ.get("GEMINI_API_KEY", "").strip()
                    model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
                    resp = await client.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                        params={"key": key},
                        json={
                            "contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 420, "responseMimeType": "application/json"},
                        },
                    )
                    resp.raise_for_status()
                    parts = (((resp.json().get("candidates") or [{}])[0].get("content") or {}).get("parts") or [{}])
                    raw_text = str(parts[0].get("text", ""))
                elif provider == "OpenAI":
                    key = os.environ.get("OPENAI_API_KEY", "").strip()
                    model = os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL
                    resp = await client.post(
                        "https://api.openai.com/v1/chat/completions",
                        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                        json={
                            "model": model,
                            "temperature": 0.2,
                            "max_tokens": 420,
                            "response_format": {"type": "json_object"},
                            "messages": [{"role": "user", "content": prompt}],
                        },
                    )
                    resp.raise_for_status()
                    raw_text = str((((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content", "")))
                else:
                    url = os.environ.get("OLLAMA_URL", "").strip().rstrip("/")
                    model = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL
                    resp = await client.post(
                        f"{url}/api/generate",
                        json={"model": model, "prompt": prompt, "stream": False, "format": "json", "options": {"temperature": 0.2}},
                    )
                    resp.raise_for_status()
                    raw_text = str(resp.json().get("response", ""))

            parsed = _extract_json_object(raw_text)
            if not parsed or not isinstance(parsed.get("discoveries"), list):
                return []

            validated: list[dict[str, Any]] = []
            for item in parsed["discoveries"][:5]:
                if not isinstance(item, dict):
                    continue
                sym = str(item.get("symbol", "")).strip().upper()
                # Strict anti-hallucination gate: MUST exist in official 10,338 SEC directory
                if sym not in self.ticker_to_company:
                    continue
                direction = str(item.get("direction", "LONG")).upper()
                if direction not in ("LONG", "SHORT"):
                    direction = "LONG"
                conv = max(40.0, min(95.0, float(item.get("conviction", 72))))
                lead = news_items[0]
                validated.append(
                    {
                        "symbol": sym,
                        "company_name": self.ticker_to_company[sym]["company_name"],
                        "cik": self.ticker_to_company[sym]["cik"],
                        "discovery_type": "LLM_CONNECTION",
                        "theme": str(item.get("theme", "AI Cross-News Reasoning"))[:64],
                        "direction": direction,
                        "base_score": conv,
                        "causal_chain": str(item.get("causal_chain", ""))[:260],
                        "trigger_headlines": [lead.title],
                        "trigger_articles": [
                            {
                                "title": lead.title,
                                "source": lead.source,
                                "sentiment": round(float(lead.sentiment_score), 3),
                                "published_at": float(lead.published_at),
                            }
                        ],
                        "order": 2,
                    }
                )
            return validated
        except Exception as exc:
            logger.debug("LLM freeform discovery skipped/failed (%s)", exc)
            return []

    async def scan(
        self,
        news_items: list[NewsItem],
        memory_graph: TemporalMemoryGraph | None = None,
        llm_strategist: LLMStrategist | None = None,
        promoted_symbols: set[str] | None = None,
        max_discoveries: int = 14,
        sec_filings: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run full All-Seeing Eye scan across 10,338 SEC stocks + 12 causal supply-chain themes."""
        now = time.time()
        sec_count = await self.ensure_sec_directory()
        promoted_set = promoted_symbols or set()

        # ------------------------------------------------------------------
        # 1. Direct SEC Entity Discovery across ALL 10,338 companies in live news
        # ------------------------------------------------------------------
        direct_hits: dict[str, dict[str, Any]] = {}
        for item in news_items[:140]:
            blob = f"{item.title} {item.summary}"
            entities = self.extract_sec_entities(blob)
            for ent in entities:
                sym = ent["symbol"]
                rec = direct_hits.setdefault(
                    sym,
                    {
                        "symbol": sym,
                        "company_name": ent["company_name"],
                        "cik": ent["cik"],
                        "sent_sum": 0.0,
                        "count": 0,
                        "high_impact": 0,
                        "headlines": [],
                        "articles": [],
                        "categories": set(),
                    },
                )
                rec["sent_sum"] += float(item.sentiment_score)
                rec["count"] += 1
                if item.impact == "HIGH":
                    rec["high_impact"] += 1
                if len(rec["headlines"]) < 3 and item.title not in rec["headlines"]:
                    rec["headlines"].append(item.title)
                    rec["articles"].append(
                        {
                            "title": item.title,
                            "source": item.source,
                            "sentiment": round(float(item.sentiment_score), 3),
                            "published_at": float(item.published_at),
                        }
                    )
                rec["categories"].add(item.category)

        # ------------------------------------------------------------------
        # 2. Causal Theme & 2nd-Order Supply-Chain Ripple Reasoning
        # ------------------------------------------------------------------
        active_themes: list[dict[str, Any]] = []
        candidates: dict[str, dict[str, Any]] = {}

        for theme in CAUSAL_THEMES:
            matched_news: list[NewsItem] = []
            for item in news_items[:140]:
                blob = f"{item.title} {item.summary}".lower()
                if any(trig in blob for trig in theme["triggers"]):
                    matched_news.append(item)
            if not matched_news:
                continue

            avg_sent = sum(n.sentiment_score for n in matched_news) / len(matched_news)
            abs_intensity = sum(abs(n.sentiment_score) + (0.25 if n.impact == "HIGH" else 0.05) for n in matched_news) / len(matched_news)
            active_themes.append(
                {
                    "id": theme["id"],
                    "name": theme["name"],
                    "headline_count": len(matched_news),
                    "sentiment": round(avg_sent, 3),
                    "top_headline": matched_news[0].title,
                }
            )
            # Respect true economic polarity: e.g. cyberattacks/blackouts/defense shocks are BULLISH for defense/security beneficiaries
            if theme.get("polarity") == "BULLISH_ON_TRIGGER":
                direction = "LONG"
            else:
                direction = "SHORT" if avg_sent < -0.18 else "LONG"
            base_theme_score = min(84.0, 56.0 + len(matched_news) * 3.5 + abs_intensity * 18.0)

            trigger_articles = [
                {
                    "title": n.title,
                    "source": n.source,
                    "sentiment": round(float(n.sentiment_score), 3),
                    "published_at": float(n.published_at),
                }
                for n in matched_news[:2]
            ]

            for ben in theme["beneficiaries"]:
                sym = ben["symbol"]
                comp = self.ticker_to_company.get(sym)
                if not comp:
                    continue
                # Prefer hidden gems (non-core stocks) slightly so under-the-radar opportunities surface
                gem_bonus = 5.0 if sym not in SYMBOL_MAP else 0.0
                score = min(90.0, base_theme_score + gem_bonus + (2.0 if ben["order"] == 2 else 0.0))
                chain = (
                    f"{theme['name']} ({len(matched_news)} live headlines) -> "
                    f"{theme['mechanism']} -> "
                    f"{'2nd-order' if ben['order'] == 2 else '1st-order'} play {sym} ({ben['role']}): {ben['thesis']}."
                )
                existing = candidates.get(sym)
                if existing is None or score > existing["base_score"]:
                    candidates[sym] = {
                        "symbol": sym,
                        "company_name": comp["company_name"],
                        "cik": comp["cik"],
                        "discovery_type": "CAUSAL_RIPPLE",
                        "theme": theme["name"],
                        "direction": direction,
                        "base_score": score,
                        "causal_chain": chain,
                        "trigger_headlines": [n.title for n in matched_news[:2]],
                        "trigger_articles": trigger_articles,
                        "order": ben["order"],
                    }

        # Merge Direct News Hidden Gems with STRICT company-specific catalyst themes (ZERO cross-company merging!)
        _CAT_LABELS = {
            "EARNINGS": "Earnings catalyst",
            "REGULATION": "Regulatory / FDA catalyst",
            "MACRO": "Macro catalyst",
            "MARKET": "Analyst / market catalyst",
            "GENERAL": "Direct SEC mention",
        }
        for sym, rec in direct_hits.items():
            if sym in SYMBOL_MAP and sym in candidates:
                continue
            avg_s = rec["sent_sum"] / max(rec["count"], 1)
            if abs(avg_s) < 0.08 and rec["count"] < 2 and sym in SYMBOL_MAP:
                continue
            direction = "SHORT" if avg_s < -0.10 else "LONG"
            gem_bonus = 10.0 if sym not in SYMBOL_MAP else 0.0
            score = min(92.0, 54.0 + gem_bonus + rec["count"] * 5.0 + rec["high_impact"] * 6.0 + abs(avg_s) * 20.0)
            sorted_cats = sorted(rec["categories"])
            primary_cat = next((c for c in ("EARNINGS", "REGULATION", "MACRO", "MARKET") if c in rec["categories"]), "GENERAL")
            specific_theme = f"{_CAT_LABELS.get(primary_cat, 'Direct SEC mention')} · {sym}"
            cat_str = ", ".join(sorted_cats)
            chain = (
                f"Direct live news mention across {rec['count']} article(s) [{cat_str}, sentiment {avg_s:+.2f}] -> "
                f"Official SEC issuer {rec['company_name']} ({sym}, CIK {rec['cik']}) flagged for quantitative screening."
            )
            existing = candidates.get(sym)
            if existing is None or (sym not in SYMBOL_MAP and existing["discovery_type"] != "DIRECT_NEWS"):
                candidates[sym] = {
                    "symbol": sym,
                    "company_name": rec["company_name"],
                    "cik": rec["cik"],
                    "discovery_type": "DIRECT_NEWS",
                    "theme": specific_theme,
                    "direction": direction,
                    "base_score": score,
                    "causal_chain": chain,
                    "trigger_headlines": rec["headlines"],
                    "trigger_articles": rec["articles"],
                    "order": 1,
                }

        # ------------------------------------------------------------------
        # 2b. Official SEC EDGAR Live Form 4 Insider Clusters & Form 8-K Material Events
        # ------------------------------------------------------------------
        for filing in (sec_filings or [])[:12]:
            sym = str(filing.get("symbol", "")).strip().upper()
            if not sym:
                continue
            kind = str(filing.get("signal_kind", "SEC_8K_EVENT"))
            is_cluster = kind == "SEC_FORM4_CLUSTER"
            cluster_cnt = int(filing.get("cluster_count", 1))
            f_sent = float(filing.get("sentiment", 0.25))
            direction = str(filing.get("direction", "LONG"))
            gem_bonus = 8.0 if sym not in SYMBOL_MAP else 0.0
            if is_cluster:
                base_score = min(93.0, 74.0 + gem_bonus + min(10.0, cluster_cnt * 3.0))
                theme_lbl = f"SEC Form 4 Insider Cluster · {sym}"
                chain = (
                    f"Primary US SEC EDGAR Form 4 Cluster ({cluster_cnt} concurrent insider filings) -> "
                    f"Official issuer {filing.get('company_name', sym)} ({sym}, CIK {filing.get('cik', '')}) "
                    f"flagged ahead of mainstream media."
                )
            elif kind == "SEC_8K_EVENT":
                base_score = min(90.0, 68.0 + gem_bonus + abs(f_sent) * 18.0)
                items_list = filing.get("items") or []
                item_tag = f"Item {items_list[0]}" if items_list else "Material Filing"
                theme_lbl = f"SEC Form 8-K ({item_tag}) · {sym}"
                raw_sum = str(filing.get("summary", "")).strip()
                if len(raw_sum) > 155:
                    raw_sum = raw_sum[:152].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
                chain = (
                    f"Primary US SEC EDGAR Form 8-K ({item_tag}) -> {raw_sum} "
                    f"[{sym}, CIK {filing.get('cik', '')}]."
                )
            else:
                continue  # Single routine Form 4 without cluster is lower signal; focus on clusters & 8-Ks

            existing = candidates.get(sym)
            if existing is None or base_score > existing["base_score"]:
                headline = str(filing.get("headline", f"SEC Filing: {sym}"))
                candidates[sym] = {
                    "symbol": sym,
                    "company_name": str(filing.get("company_name", sym)),
                    "cik": str(filing.get("cik", "")),
                    "discovery_type": kind,
                    "theme": theme_lbl,
                    "direction": direction,
                    "base_score": base_score,
                    "causal_chain": chain,
                    "trigger_headlines": [headline],
                    "trigger_articles": [
                        {
                            "title": headline,
                            "source": str(filing.get("source", "SEC EDGAR")),
                            "sentiment": round(f_sent, 3),
                            "published_at": float(filing.get("filed_at", now)),
                        }
                    ],
                    "order": 1,
                }

        # ------------------------------------------------------------------
        # 3. Optional Free-Form LLM Reasoning Pass (Ollama / Gemini / OpenAI)
        # ------------------------------------------------------------------
        llm_discoveries = await self._run_llm_freeform_discovery(news_items, llm_strategist)
        for ld in llm_discoveries:
            candidates[ld["symbol"]] = ld

        # Rank shortlist favoring hidden gems & high base conviction before Yahoo live quant check
        shortlist = sorted(
            candidates.values(),
            key=lambda c: (1 if c["symbol"] not in SYMBOL_MAP else 0, c["base_score"]),
            reverse=True,
        )[: max_discoveries + 4]

        # ------------------------------------------------------------------
        # 4. Live Yahoo Finance Quantitative Reality Check (Early Entry vs Exhausted + Liquidity)
        # ------------------------------------------------------------------
        quant_results = await asyncio.gather(
            *(self._fetch_yahoo_quick_quant(c["symbol"]) for c in shortlist),
            return_exceptions=True,
        )

        final_discoveries: list[dict[str, Any]] = []
        for cand, qres in zip(shortlist, quant_results):
            q = qres if isinstance(qres, dict) else None
            if q is None:
                continue
            sym = cand["symbol"]
            # Institutional quality gate: never clutter Radar or Causal Flow with illiquid sub-$5 penny stocks
            if not q.get("is_liquid", True) and sym not in SYMBOL_MAP:
                continue
            chg_1d = q["change_1d_pct"]
            chg_5d = q["change_5d_pct"]
            chg_1m = q["change_1m_pct"]
            vol_surge = q["volume_surge"]
            direction = cand["direction"]

            adj = 0.0
            if vol_surge >= 1.35:
                adj += min(8.0, (vol_surge - 1.0) * 4.5)
            dir_5d = chg_5d if direction == "LONG" else -chg_5d
            if 1.0 <= dir_5d <= 12.0:
                adj += 5.0
            elif dir_5d > 22.0:
                adj -= 12.0
            elif dir_5d < -12.0:
                adj -= 5.0

            conviction = round(max(15.0, min(97.0, cand["base_score"] + adj)), 1)
            is_hidden_gem = sym not in SYMBOL_MAP
            record = {
                "symbol": sym,
                "company_name": cand["company_name"],
                "cik": cand["cik"],
                "discovery_type": cand["discovery_type"],
                "theme": cand["theme"],
                "direction": direction,
                "conviction_score": conviction,
                "causal_chain": cand["causal_chain"],
                "trigger_headlines": cand["trigger_headlines"],
                "trigger_articles": cand.get("trigger_articles", []),
                "price": q["price"],
                "change_1d_pct": chg_1d,
                "change_5d_pct": chg_5d,
                "change_1m_pct": chg_1m,
                "volume_surge": vol_surge,
                "dollar_volume_usd": q.get("dollar_volume_usd", 0.0),
                "is_liquid": q.get("is_liquid", True),
                "market_state": q["market_state"],
                "is_hidden_gem": is_hidden_gem,
                "order": cand["order"],
                "promoted_to_live": (sym in promoted_set or sym in SYMBOL_MAP),
            }
            final_discoveries.append(record)

            # Record STRICT 2-hop provenance edges (NewsEvent -> Theme -> Symbol) in Temporal Knowledge Graph
            if memory_graph is not None:
                try:
                    th_id = f"theme:{re.sub(r'[^a-z0-9]+', '_', cand['theme'].lower()).strip('_')}"
                    sym_id = f"symbol:{sym}"
                    memory_graph.upsert_node(
                        th_id,
                        "Theme",
                        cand["theme"],
                        {"last_seen": now, "discovery_type": cand["discovery_type"]},
                        now=now,
                    )
                    memory_graph.upsert_node(
                        sym_id,
                        "Symbol",
                        sym,
                        {"company_name": cand["company_name"], "cik": cand["cik"]},
                        now=now,
                    )
                    memory_graph.upsert_edge(
                        th_id,
                        "CAUSAL_RIPPLE",
                        sym_id,
                        weight=conviction / 100.0,
                        props={"direction": direction, "order": cand["order"], "type": cand["discovery_type"]},
                        now=now,
                    )
                    for art in cand.get("trigger_articles", [])[:2]:
                        title = str(art.get("title", "")).strip()
                        if not title:
                            continue
                        n_slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:48]
                        news_id = f"news:{n_slug}"
                        memory_graph.upsert_node(
                            news_id,
                            "NewsEvent",
                            title[:140],
                            {
                                "source": art.get("source", ""),
                                "sentiment": art.get("sentiment", 0.0),
                                "published_at": art.get("published_at", now),
                            },
                            now=now,
                        )
                        memory_graph.upsert_edge(
                            news_id,
                            "TRIGGERS",
                            th_id,
                            weight=max(0.2, abs(float(art.get("sentiment", 0.0)))),
                            props={"source": art.get("source", "")},
                            now=now,
                        )
                except Exception:
                    pass

        final_discoveries.sort(key=lambda d: (d["conviction_score"], 1 if d["is_hidden_gem"] else 0), reverse=True)
        active_themes.sort(key=lambda t: t["headline_count"], reverse=True)

        snapshot = {
            "sec_universe_size": sec_count,
            "scanned_headlines": len(news_items),
            "active_themes": active_themes[:10],
            "discoveries": final_discoveries[:max_discoveries],
            "llm_powered": bool(llm_strategist and llm_strategist.is_active),
            "llm_provider": llm_strategist.provider_name if llm_strategist else None,
            "last_scan_at": now,
        }
        self.last_snapshot = snapshot
        return snapshot
