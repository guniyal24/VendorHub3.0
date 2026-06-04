from __future__ import annotations

import asyncio
from typing import Dict, List, Optional
from urllib.parse import urlparse

import httpx

from .config import Settings
from .utils import dedupe, domain_from_url, now_iso


DIRECTORY_DOMAINS = {
    "aajjo.com", "accio.com", "alibaba.com", "amazon.com", "amazon.in", "ambitionbox.com",
    "bossgoo.com", "dial4trade.com", "dnb.com", "ebay.com", "ecvv.com",
    "europages.com", "exportersindia.com", "facebook.com", "glassdoor.com",
    "globalsources.com", "google.com", "imimg.com", "indiamart.com",
    "instagram.com", "iqsdirectory.com", "justdial.com", "kompass.com",
    "linkedin.com", "made-in-china.com", "metoree.com", "piceapp.com",
    "scribd.com", "sulekha.com", "thomasnet.com", "tradeindia.com",
    "tradewheel.com", "trustpilot.com",
    "wikipedia.org", "yellowpages.com", "youtube.com",
}

SOURCE_TIERS: Dict[str, Dict[str, object]] = {
    "gov": {"tier": "high", "weight": 1.0, "label": "Government Registry"},
    "dnb.com": {"tier": "high", "weight": 0.95, "label": "D&B Business Registry"},
    "reuters.com": {"tier": "high", "weight": 0.9, "label": "Reuters"},
    "alibaba.com": {"tier": "medium-high", "weight": 0.8, "label": "Alibaba"},
    "accio.com": {"tier": "medium", "weight": 0.6, "label": "Accio"},
    "bossgoo.com": {"tier": "medium", "weight": 0.6, "label": "Bossgoo"},
    "dial4trade.com": {"tier": "medium", "weight": 0.6, "label": "Dial4Trade"},
    "ebay.com": {"tier": "medium", "weight": 0.55, "label": "eBay"},
    "iqsdirectory.com": {"tier": "medium", "weight": 0.65, "label": "IQS Directory"},
    "metoree.com": {"tier": "medium", "weight": 0.6, "label": "Metoree"},
    "tradewheel.com": {"tier": "medium", "weight": 0.6, "label": "TradeWheel"},
    "thomasnet.com": {"tier": "medium-high", "weight": 0.85, "label": "ThomasNet"},
    "globalsources.com": {"tier": "medium-high", "weight": 0.8, "label": "Global Sources"},
    "made-in-china.com": {"tier": "medium-high", "weight": 0.75, "label": "Made-in-China"},
    "indiamart.com": {"tier": "medium-high", "weight": 0.75, "label": "IndiaMart"},
    "tradeindia.com": {"tier": "medium-high", "weight": 0.72, "label": "TradeIndia"},
    "europages.com": {"tier": "medium-high", "weight": 0.78, "label": "Europages"},
    "kompass.com": {"tier": "medium-high", "weight": 0.8, "label": "Kompass"},
    "trustpilot.com": {"tier": "medium", "weight": 0.7, "label": "Trustpilot"},
    "linkedin.com": {"tier": "medium", "weight": 0.7, "label": "LinkedIn"},
    "justdial.com": {"tier": "medium", "weight": 0.65, "label": "JustDial"},
}


def is_directory_domain(domain: str) -> bool:
    clean = (domain or "").lower().removeprefix("www.")
    return any(clean == d or clean.endswith("." + d) for d in DIRECTORY_DOMAINS)


def classify_source(url: str) -> Dict[str, object]:
    domain = domain_from_url(url)
    for key, value in SOURCE_TIERS.items():
        if key in domain:
            return value
    if domain.endswith(".gov") or ".gov." in domain or domain.endswith(".gov.in"):
        return {"tier": "high", "weight": 1.0, "label": "Government Site"}
    if is_directory_domain(domain):
        return {"tier": "medium", "weight": 0.55, "label": "Directory / Social"}
    return {"tier": "medium-high", "weight": 0.75, "label": "Official Site"}


def to_source(url: str, query: Optional[str] = None) -> Dict[str, object]:
    info = classify_source(url)
    return {
        "url": url,
        "tier": info["tier"],
        "label": info["label"],
        "trustWeight": info["weight"],
        "fetchedAt": now_iso(),
        "sourceQuery": query,
    }


class SearchClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def search_many(
        self,
        queries: List[str],
        country: Optional[str] = None,
        max_queries: Optional[int] = None,
        pages_per_query: Optional[int] = None,
        results_per_page: Optional[int] = None,
        geo: Optional[str] = None,
    ) -> List[Dict[str, object]]:
        """Search across multiple queries.

        ``country`` is used purely for *context* (e.g. building region queries)
        but is NOT appended to query text and does NOT set the Google ``gl``
        geo-location parameter by default.  Pass an explicit ``geo`` code (e.g.
        ``"in"``) only when you deliberately want Google to bias results toward
        a specific country (rarely needed).
        """
        if not self.settings.serper_api_key:
            raise ValueError("SERPER_API_KEY is not configured.")

        unique_queries = dedupe(queries)[: max_queries or self.settings.max_discovery_queries]
        pages = pages_per_query or self.settings.search_pages_per_query
        per_page = results_per_page or self.settings.search_results_per_page
        requests = [(q, page) for q in unique_queries for page in range(1, pages + 1)]

        results: List[Dict[str, object]] = []
        seen = set()
        sem = asyncio.Semaphore(5)

        async with httpx.AsyncClient(timeout=self.settings.http_timeout_seconds) as client:
            async def one(query: str, page: int) -> List[Dict[str, object]]:
                async with sem:
                    return await self._serper_page(client, query, page, per_page, geo)

            batches = await asyncio.gather(*(one(q, p) for q, p in requests), return_exceptions=True)

        for batch in batches:
            if isinstance(batch, Exception):
                continue
            for item in batch:
                url = str(item.get("url", ""))
                if url and url not in seen:
                    seen.add(url)
                    results.append(item)
        return results

    async def _serper_page(
        self,
        client: httpx.AsyncClient,
        query: str,
        page: int,
        num: int,
        geo: Optional[str],
    ) -> List[Dict[str, object]]:
        """Execute one Serper search page.

        ``geo`` is the optional Google ``gl`` code (e.g. ``"in"`` for India).
        When ``None`` the search is run globally — this is the default for
        discovery so that international OEMs are not filtered out.
        """
        payload: Dict[str, object] = {"q": query, "num": num, "page": page}
        if geo:
            payload["gl"] = geo
        res = await client.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": self.settings.serper_api_key, "Content-Type": "application/json"},
            json=payload,
        )
        res.raise_for_status()
        data = res.json()
        out = []
        for pos, item in enumerate(data.get("organic", []), start=1):
            url = item.get("link")
            if not url:
                continue
            domain = urlparse(url).hostname or ""
            out.append({
                "url": url,
                "title": item.get("title", ""),
                "snippet": item.get("snippet", ""),
                "domain": domain.removeprefix("www."),
                "query": query,
                "position": item.get("position", pos),
            })
        return out


def country_code(country: Optional[str]) -> str:
    if not country:
        return "us"
    mapping = {
        "india": "in", "united states": "us", "usa": "us", "us": "us", "china": "cn",
        "germany": "de", "uk": "gb", "united kingdom": "gb", "japan": "jp",
        "italy": "it", "france": "fr", "spain": "es", "canada": "ca",
        "australia": "au", "turkey": "tr", "vietnam": "vn", "singapore": "sg",
    }
    return mapping.get(country.lower().strip(), "us")
