"""Live Official US SEC EDGAR Form 4 (Insider Transactions) & Form 8-K (Material Events) Scanner.

Polls the official US Securities & Exchange Commission Atom feeds:
  - Form 8-K (Material Agreements, Earnings/Guidance, M&A, Reg FD disclosures)
  - Form 4   (Corporate Insider Buy/Sell filings & Multi-Insider Cluster detection)

Maps every filing's CIK against Meridian's 10,338-issuer SEC directory so under-the-radar
public companies surface directly from primary regulatory filings before retail news.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

import httpx

from backend.config import SEC_USER_AGENT

logger = logging.getLogger("meridian.sec_filings")

SEC_CURRENT_8K_URL = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&owner=include&count=40&output=atom"
SEC_CURRENT_4_URL = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=4&owner=include&count=60&output=atom"

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
CIK_IN_TITLE_RE = re.compile(r"\((\d{6,10})\)")
ITEM_RE = re.compile(r"Item\s+(\d+\.\d+)", flags=re.IGNORECASE)

# High-signal SEC Form 8-K items (official SEC item definitions)
HIGH_SIGNAL_8K_ITEMS: dict[str, tuple[str, str, float]] = {
    "1.01": ("Material Definitive Agreement", "LONG", 0.45),
    "1.02": ("Termination of Material Agreement", "SHORT", -0.55),
    "2.01": ("Acquisition / Disposition of Assets", "LONG", 0.35),
    "2.02": ("Results of Operations / Financial Condition", "LONG", 0.25),
    "2.05": ("Restructuring / Exit Costs", "SHORT", -0.45),
    "2.06": ("Material Impairment", "SHORT", -0.65),
    "3.01": ("Delisting / Listing Deficiency Notice", "SHORT", -0.80),
    "4.02": ("Non-Reliance on Previously Issued Financials", "SHORT", -0.85),
    "5.02": ("Executive / Director Departure or Appointment", "LONG", 0.10),
    "7.01": ("Regulation FD Disclosure", "LONG", 0.20),
    "8.01": ("Other Material Events", "LONG", 0.18),
}


def _parse_iso_timestamp(ts_str: str | None) -> float:
    if not ts_str:
        return time.time()
    try:
        dt = datetime.fromisoformat(ts_str.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return time.time()


def parse_sec_atom_entries(xml_text: str, form_type: str) -> list[dict[str, Any]]:
    """Parse official SEC EDGAR Atom feed XML into normalized filing dicts."""
    if not xml_text or "<feed" not in xml_text:
        return []
    entries: list[dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.debug("SEC Atom XML parse error (%s): %s", form_type, exc)
        return []

    for el in root.findall("atom:entry", ATOM_NS):
        title = (el.findtext("atom:title", default="", namespaces=ATOM_NS) or "").strip()
        summary = (el.findtext("atom:summary", default="", namespaces=ATOM_NS) or "").strip()
        updated = (el.findtext("atom:updated", default="", namespaces=ATOM_NS) or "").strip()
        link_el = el.find("atom:link", ATOM_NS)
        href = link_el.attrib.get("href", "") if link_el is not None else ""

        cik_match = CIK_IN_TITLE_RE.search(title)
        if not cik_match:
            continue
        cik = cik_match.group(1).zfill(10)

        # Strip HTML tags from SEC Atom summary
        clean_summary = re.sub(r"<[^>]+>", " ", summary)
        clean_summary = re.sub(r"\s+", " ", clean_summary).strip()

        # Extract official 8-K item codes if present
        items = sorted(set(ITEM_RE.findall(f"{title} {clean_summary}")))

        # Identify whether a Form 4 entry is the Issuer (not the Reporting person)
        is_issuer_entry = "(issuer)" in title.lower() or form_type != "4"

        entries.append(
            {
                "form_type": form_type,
                "cik": cik,
                "title": title,
                "summary": clean_summary[:300],
                "url": href,
                "filed_at": _parse_iso_timestamp(updated),
                "items": items,
                "is_issuer_entry": is_issuer_entry,
            }
        )
    return entries


class SECFilingsScanner:
    """Asynchronous scanner for live SEC EDGAR Form 4 (Insider) & Form 8-K (Material Events)."""

    def __init__(self, timeout: float = 10.0) -> None:
        self._client = httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            headers={
                "User-Agent": SEC_USER_AGENT,
                "Accept": "application/atom+xml, application/xml, text/xml;q=0.9",
            },
        )
        self._last_scan_at: float = 0.0
        self.last_events: list[dict[str, Any]] = []
        self.last_scan_stats: dict[str, Any] = {
            "form_8k_count": 0,
            "form_4_count": 0,
            "matched_issuers": 0,
            "insider_clusters": 0,
            "updated_at": 0.0,
        }

    async def close(self) -> None:
        await self._client.aclose()

    async def _fetch_feed(self, url: str, form_type: str) -> list[dict[str, Any]]:
        try:
            resp = await self._client.get(url)
            if resp.status_code != 200:
                logger.debug("SEC %s feed HTTP %d", form_type, resp.status_code)
                return []
            return parse_sec_atom_entries(resp.text, form_type)
        except Exception as exc:
            logger.debug("SEC %s feed fetch failed: %s", form_type, exc)
            return []

    async def scan_filings(
        self,
        cik_to_company: dict[str, dict[str, str]],
        min_interval_s: float = 120.0,
    ) -> list[dict[str, Any]]:
        """Fetch live Form 8-K & Form 4 feeds and map to official SEC tickers."""
        now = time.time()
        if self.last_events and (now - self._last_scan_at) < min_interval_s:
            return list(self.last_events)

        if not cik_to_company:
            return []

        raw_8k, raw_4 = await asyncio.gather(
            self._fetch_feed(SEC_CURRENT_8K_URL, "8-K"),
            self._fetch_feed(SEC_CURRENT_4_URL, "4"),
        )

        events: list[dict[str, Any]] = []
        seen_keys: set[str] = set()

        # 1. Process Form 8-K Material Corporate Events
        for f in raw_8k:
            comp = cik_to_company.get(f["cik"])
            if not comp:
                continue
            sym = comp["symbol"]
            key = f"8K:{sym}:{','.join(f['items'])}"
            if key in seen_keys:
                continue
            seen_keys.add(key)

            # Determine direction & conviction from official SEC 8-K Item codes
            direction = "LONG"
            sentiment = 0.20
            item_desc = "Material Corporate Disclosure"
            for code in f["items"]:
                if code in HIGH_SIGNAL_8K_ITEMS:
                    item_desc, direction, sentiment = HIGH_SIGNAL_8K_ITEMS[code]
                    break

            items_label = f"Item {', '.join(f['items'][:3])}" if f["items"] else "Current Report"
            events.append(
                {
                    "symbol": sym,
                    "company_name": comp["company_name"],
                    "cik": f["cik"],
                    "form_type": "8-K",
                    "signal_kind": "SEC_8K_EVENT",
                    "direction": direction,
                    "sentiment": sentiment,
                    "headline": f"SEC Form 8-K ({items_label}): {comp['company_name']} — {item_desc}",
                    "summary": f["summary"] or item_desc,
                    "source": "SEC EDGAR Form 8-K",
                    "url": f["url"],
                    "filed_at": f["filed_at"],
                    "items": f["items"],
                    "cluster_count": 1,
                }
            )

        # 2. Process Form 4 Insider Transactions & Multi-Insider Cluster Detection
        form4_by_cik: dict[str, list[dict[str, Any]]] = {}
        for f in raw_4:
            if not f.get("is_issuer_entry"):
                continue
            if f["cik"] in cik_to_company:
                form4_by_cik.setdefault(f["cik"], []).append(f)

        insider_clusters = 0
        for cik, filings in form4_by_cik.items():
            comp = cik_to_company[cik]
            sym = comp["symbol"]
            count = len(filings)
            if count >= 2:
                insider_clusters += 1
            newest = max(filings, key=lambda x: x["filed_at"])
            is_cluster = count >= 2
            events.append(
                {
                    "symbol": sym,
                    "company_name": comp["company_name"],
                    "cik": cik,
                    "form_type": "4",
                    "signal_kind": "SEC_FORM4_CLUSTER" if is_cluster else "SEC_FORM4_INSIDER",
                    "direction": "LONG",
                    "sentiment": 0.62 if is_cluster else 0.30,
                    "headline": (
                        f"SEC Form 4 Insider Cluster ({count} filings): {comp['company_name']} ({sym})"
                        if is_cluster
                        else f"SEC Form 4 Insider Filing: {comp['company_name']} ({sym})"
                    ),
                    "summary": (
                        f"{count} concurrent SEC Form 4 insider filings detected for {comp['company_name']} "
                        f"(CIK {cik}) in the live EDGAR feed."
                    ),
                    "source": "SEC EDGAR Form 4",
                    "url": newest["url"],
                    "filed_at": newest["filed_at"],
                    "items": [],
                    "cluster_count": count,
                }
            )

        # Prioritize multi-insider Form 4 clusters and high-signal 8-K items first
        events.sort(
            key=lambda e: (
                1 if e["signal_kind"] == "SEC_FORM4_CLUSTER" else 0,
                abs(float(e["sentiment"])),
                float(e["filed_at"]),
            ),
            reverse=True,
        )

        self.last_events = events[:30]
        self._last_scan_at = now
        self.last_scan_stats = {
            "form_8k_count": len(raw_8k),
            "form_4_count": len(raw_4),
            "matched_issuers": len(self.last_events),
            "insider_clusters": insider_clusters,
            "updated_at": now,
        }
        return list(self.last_events)
