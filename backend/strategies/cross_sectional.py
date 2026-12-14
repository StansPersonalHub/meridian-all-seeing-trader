"""Cross-Sectional Relative Strength Ranker, Sector Clustering, and Pairwise Correlation Engine.

Institutional systematic desks rarely trade a stock in isolation:
  - Cross-Sectional Relative Strength ranks every equity vs. SPY (and crypto vs. BTC-USD)
    combining 1h intraday momentum and 1d/24h excess return so leaders are prioritized
    and weak laggard breakouts are systematically filtered out.
  - Sector Cluster Normalization + Empirical Return Correlation prevents disguised
    single-sector bets (e.g. holding NVDA + AMD + ASML + MU simultaneously).
"""

from __future__ import annotations

import math
from typing import Any

from backend.config import SymbolSpec
from backend.models import Candle, MarketTick

# Canonical sector clusters for correlated equity/crypto exposure control
SYMBOL_SECTOR_OVERRIDES: dict[str, str] = {
    # Semiconductors & AI Compute
    "NVDA": "Semiconductors",
    "AMD": "Semiconductors",
    "ASML": "Semiconductors",
    "MU": "Semiconductors",
    "AVGO": "Semiconductors",
    "KLAC": "Semiconductors",
    "LRCX": "Semiconductors",
    "AMAT": "Semiconductors",
    "ONTO": "Semiconductors",
    "TSM": "Semiconductors",
    "INTC": "Semiconductors",
    "SMCI": "Semiconductors",
    "ARM": "Semiconductors",
    # AI Data Center / Power / Cooling
    "VRT": "AI Infrastructure & Power",
    "CLS": "AI Infrastructure & Power",
    "MOD": "AI Infrastructure & Power",
    "ANET": "AI Infrastructure & Power",
    "COHR": "AI Infrastructure & Power",
    "CRDO": "AI Infrastructure & Power",
    "CEG": "AI Infrastructure & Power",
    "VST": "AI Infrastructure & Power",
    "GEV": "AI Infrastructure & Power",
    "CCJ": "AI Infrastructure & Power",
    "PWR": "AI Infrastructure & Power",
    "OKLO": "AI Infrastructure & Power",
    # Mega-Cap Tech / Cloud / Platforms
    "AAPL": "Mega-Cap Tech",
    "MSFT": "Mega-Cap Tech",
    "AMZN": "Mega-Cap Tech",
    "META": "Mega-Cap Tech",
    "GOOGL": "Mega-Cap Tech",
    "GOOG": "Mega-Cap Tech",
    "ORCL": "Mega-Cap Tech",
    # Cybersecurity
    "CRWD": "Cybersecurity",
    "PANW": "Cybersecurity",
    "ZS": "Cybersecurity",
    "NET": "Cybersecurity",
    "S": "Cybersecurity",
    # Defense & Space
    "PLTR": "Defense & Space",
    "RKLB": "Defense & Space",
    "AVAV": "Defense & Space",
    "KTOS": "Defense & Space",
    "ASTS": "Defense & Space",
    "LMT": "Defense & Space",
    "RTX": "Defense & Space",
    # Healthcare / Biotech / GLP-1
    "LLY": "Healthcare & Biotech",
    "VKTX": "Healthcare & Biotech",
    "HIMS": "Healthcare & Biotech",
    "ISRG": "Healthcare & Biotech",
    "VRTX": "Healthcare & Biotech",
    "NVO": "Healthcare & Biotech",
    # Financials & FinTech
    "JPM": "Financials & FinTech",
    "GS": "Financials & FinTech",
    "KKR": "Financials & FinTech",
    "HOOD": "Financials & FinTech",
    "SOFI": "Financials & FinTech",
    "AXP": "Financials & FinTech",
    "PFG": "Financials & FinTech",
    # Energy & Commodities
    "LNG": "Energy & Commodities",
    "SLB": "Energy & Commodities",
    "FRO": "Energy & Commodities",
    "OXY": "Energy & Commodities",
    "XOM": "Energy & Commodities",
    "CVX": "Energy & Commodities",
    "FCX": "Energy & Commodities",
    "AEM": "Energy & Commodities",
    # Broad Market ETFs
    "SPY": "Broad Market ETF",
    "QQQ": "Broad Market ETF",
    # Crypto
    "BTC-USD": "Crypto",
    "ETH-USD": "Crypto",
    "SOL-USD": "Crypto",
    "LINK-USD": "Crypto",
}


def get_sector_cluster(symbol: str, spec: SymbolSpec | None = None) -> str:
    """Map any symbol to a canonical correlated sector cluster for risk concentration limits."""
    sym = symbol.strip().upper()
    if sym in SYMBOL_SECTOR_OVERRIDES:
        return SYMBOL_SECTOR_OVERRIDES[sym]
    if "-" in sym or (spec is not None and spec.asset_class == "crypto"):
        return "Crypto"
    if spec is not None and spec.sector:
        sec_low = spec.sector.lower()
        if any(k in sec_low for k in ("semi", "chip", "litho")):
            return "Semiconductors"
        if any(k in sec_low for k in ("cyber", "security", "zero-trust")):
            return "Cybersecurity"
        if any(k in sec_low for k in ("nuclear", "grid", "power", "cooling", "data center")):
            return "AI Infrastructure & Power"
        if any(k in sec_low for k in ("defense", "space", "drone", "aero")):
            return "Defense & Space"
        if any(k in sec_low for k in ("bio", "pharma", "med", "glp", "health")):
            return "Healthcare & Biotech"
        if any(k in sec_low for k in ("bank", "fin", "credit", "fintech")):
            return "Financials & FinTech"
        if any(k in sec_low for k in ("oil", "energy", "lng", "mining", "copper", "gold")):
            return "Energy & Commodities"
        if any(k in sec_low for k in ("cloud", "software", "tech", "ai")):
            return "Mega-Cap Tech"
        return spec.sector[:28]
    return "General Equities"


def compute_return_correlation(candles_a: list[Candle], candles_b: list[Candle], lookback: int = 40) -> float:
    """Compute Pearson return correlation between two candle series aligned by timestamp."""
    if len(candles_a) < 8 or len(candles_b) < 8:
        return 0.0

    map_a = {c.timestamp: c.close for c in candles_a[-lookback - 2 :] if c.close > 0}
    map_b = {c.timestamp: c.close for c in candles_b[-lookback - 2 :] if c.close > 0}
    common_ts = sorted(set(map_a.keys()) & set(map_b.keys()))
    if len(common_ts) < 8:
        # Fallback: align by index on the tail when timestamps differ slightly across venues
        n = min(len(candles_a), len(candles_b), lookback + 1)
        pa = [c.close for c in candles_a[-n:] if c.close > 0]
        pb = [c.close for c in candles_b[-n:] if c.close > 0]
        m = min(len(pa), len(pb))
        if m < 8:
            return 0.0
        pa = pa[-m:]
        pb = pb[-m:]
    else:
        pa = [map_a[t] for t in common_ts]
        pb = [map_b[t] for t in common_ts]

    ra = [(pa[i] - pa[i - 1]) / pa[i - 1] for i in range(1, len(pa)) if pa[i - 1] > 0]
    rb = [(pb[i] - pb[i - 1]) / pb[i - 1] for i in range(1, len(pb)) if pb[i - 1] > 0]
    n = min(len(ra), len(rb))
    if n < 6:
        return 0.0
    ra = ra[-n:]
    rb = rb[-n:]

    mean_a = sum(ra) / n
    mean_b = sum(rb) / n
    cov = sum((a - mean_a) * (b - mean_b) for a, b in zip(ra, rb))
    var_a = sum((a - mean_a) ** 2 for a in ra)
    var_b = sum((b - mean_b) ** 2 for b in rb)
    denom = math.sqrt(var_a * var_b)
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, cov / denom))


def compute_cross_sectional_ranks(
    ticks: dict[str, MarketTick],
    candles_1h_map: dict[str, list[Candle]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Rank every equity vs SPY and every crypto vs BTC-USD using 1d + 1h excess strength."""
    candles_1h_map = candles_1h_map or {}

    def _ret_1h(sym: str) -> float:
        bars = candles_1h_map.get(sym) or []
        if len(bars) >= 2 and bars[-2].close > 0:
            return ((bars[-1].close - bars[-2].close) / bars[-2].close) * 100.0
        return 0.0

    spy_1d = float(ticks["SPY"].change_24h_pct) if "SPY" in ticks else 0.0
    spy_1h = _ret_1h("SPY")
    btc_1d = float(ticks["BTC-USD"].change_24h_pct) if "BTC-USD" in ticks else 0.0
    btc_1h = _ret_1h("BTC-USD")

    raw_by_class: dict[str, list[tuple[str, float, float, float]]] = {"equity": [], "crypto": []}
    for sym, tick in ticks.items():
        if tick.price <= 0:
            continue
        r1d = float(tick.change_24h_pct)
        r1h = _ret_1h(sym)
        if tick.asset_class == "equity":
            excess_1d = r1d - spy_1d
            excess_1h = r1h - spy_1h
            # Weighted relative strength composite (%)
            rs_comp = 0.65 * excess_1d + 0.35 * (excess_1h * 2.5)
            raw_by_class["equity"].append((sym, rs_comp, excess_1d, excess_1h))
        else:
            excess_1d = r1d - btc_1d
            excess_1h = r1h - btc_1h
            rs_comp = 0.65 * excess_1d + 0.35 * (excess_1h * 2.5)
            raw_by_class["crypto"].append((sym, rs_comp, excess_1d, excess_1h))

    rankings: dict[str, dict[str, Any]] = {}
    for asset_cls, items in raw_by_class.items():
        if not items:
            continue
        items_sorted = sorted(items, key=lambda x: x[1])
        total = len(items_sorted)
        bench = "SPY" if asset_cls == "equity" else "BTC-USD"
        for idx, (sym, rs_comp, ex_1d, ex_1h) in enumerate(items_sorted):
            pct = (idx / max(1, total - 1)) * 100.0 if total > 1 else 50.0
            # Normalized score in [-1, +1] blending percentile rank and actual excess return
            pct_norm = (pct - 50.0) / 50.0
            excess_norm = math.tanh(rs_comp / 3.0)
            rs_score = max(-1.0, min(1.0, 0.55 * pct_norm + 0.45 * excess_norm))
            tier = "LEADER" if (pct >= 72.0 and rs_comp > 0.25) else ("LAGGARD" if (pct <= 28.0 and rs_comp < -0.25) else "NEUTRAL")
            rankings[sym] = {
                "symbol": sym,
                "benchmark": bench,
                "rs_percentile": round(pct, 1),
                "rs_score": round(rs_score, 4),
                "excess_1d_pct": round(ex_1d, 3),
                "excess_1h_pct": round(ex_1h, 3),
                "tier": tier,
            }

    return rankings
