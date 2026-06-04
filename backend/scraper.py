from __future__ import annotations

import re
from typing import Dict, List, Optional, Set
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

try:
    import trafilatura
except Exception:  # pragma: no cover - optional dependency fallback
    trafilatura = None

from .config import Settings
from .utils import now_iso


COMMON_VENDOR_PATHS = [
    "", "/about", "/about-us", "/company-profile", "/products", "/product", "/services",
    "/industries", "/certifications", "/quality", "/clients", "/projects", "/contact",
    "/contact-us", "/sitemap.xml",
]


class Scraper:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def scrape_text(self, url: str, max_chars: int = 12000) -> str:
        if self.settings.jina_api_key:
            text = await self._scrape_jina(url, max_chars)
            if text:
                return text
        return await self._scrape_direct(url, max_chars)

    async def scrape_vendor_domain(
        self,
        domain: str,
        evidence_urls: List[str],
        max_pages: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        limit = max_pages or self.settings.max_vendor_scrape_pages
        candidates = self._seed_urls(domain, evidence_urls)
        candidates.extend(await self._sitemap_urls(domain, limit * 4))
        pages: List[Dict[str, str]] = []
        seen: Set[str] = set()

        for url in candidates:
            if len(pages) >= limit or url in seen:
                continue
            seen.add(url)
            content = await self.scrape_text(url)
            if len(content) < 120:
                continue
            pages.append({"url": url, "content": content[:16000], "fetchedAt": now_iso(), "pageType": "official"})

            if len(pages) == 1:
                for link in await self._html_internal_links(url, domain):
                    if link not in seen and len(candidates) < limit * 4:
                        candidates.append(link)
                for link in self._extract_internal_links(content, url, domain):
                    if link not in seen and len(candidates) < limit * 4:
                        candidates.append(link)

        return pages[:limit]

    def _seed_urls(self, domain: str, evidence_urls: List[str]) -> List[str]:
        base = f"https://{domain}"
        urls = [base + path for path in COMMON_VENDOR_PATHS]
        urls.extend([u for u in evidence_urls if domain in u])
        return list(dict.fromkeys(urls))

    def _extract_internal_links(self, content: str, base_url: str, domain: str) -> List[str]:
        links = []
        hrefs = re.findall(r'href=["\']([^"\']+)["\']', content, flags=re.I)
        hrefs.extend(re.findall(r"\[[^\]]{1,120}\]\((https?://[^)\s]+|/[^)\s]+)\)", content, flags=re.I))
        raw_urls = re.findall(r'https?://[^\s)"<>]+', content, flags=re.I)
        for url in [*hrefs, *raw_urls]:
            absolute = urljoin(base_url, url)
            parsed = urlparse(absolute)
            if parsed.hostname and parsed.hostname.removeprefix("www.").endswith(domain):
                if any(key in parsed.path.lower() for key in ["about", "product", "service", "quality", "cert", "contact"]):
                    links.append(absolute.split("#")[0])
        return list(dict.fromkeys(links))

    async def _html_internal_links(self, url: str, domain: str) -> List[str]:
        try:
            async with httpx.AsyncClient(
                timeout=self.settings.http_timeout_seconds,
                follow_redirects=True,
                headers={"User-Agent": "VendorHubBot/1.0 (+vendor discovery research)"},
            ) as client:
                res = await client.get(url)
                if res.status_code >= 400:
                    return []
        except Exception:
            return []

        soup = BeautifulSoup(res.text, "lxml")
        links = []
        for tag in soup.find_all("a", href=True):
            absolute = urljoin(str(res.url), tag["href"])
            parsed = urlparse(absolute)
            if not parsed.hostname or not parsed.hostname.removeprefix("www.").endswith(domain):
                continue
            path = parsed.path.lower()
            text = tag.get_text(" ", strip=True).lower()
            signal = f"{path} {text}"
            if any(key in signal for key in ["about", "product", "service", "quality", "cert", "client", "project", "contact", "industry"]):
                links.append(absolute.split("#")[0])
        return list(dict.fromkeys(links))

    async def _sitemap_urls(self, domain: str, limit: int) -> List[str]:
        sitemap_url = f"https://{domain}/sitemap.xml"
        try:
            async with httpx.AsyncClient(timeout=self.settings.http_timeout_seconds, follow_redirects=True) as client:
                res = await client.get(sitemap_url, headers={"User-Agent": "VendorHubBot/1.0 (+vendor discovery research)"})
                if res.status_code >= 400:
                    return []
        except Exception:
            return []

        urls = []
        for loc in re.findall(r"<loc>\s*([^<]+)\s*</loc>", res.text, flags=re.I):
            parsed = urlparse(loc.strip())
            if not parsed.hostname or not parsed.hostname.removeprefix("www.").endswith(domain):
                continue
            path = parsed.path.lower()
            if any(key in path for key in ["about", "product", "service", "quality", "cert", "client", "project", "contact"]):
                urls.append(loc.strip().split("#")[0])
            if len(urls) >= limit:
                break
        return list(dict.fromkeys(urls))

    async def _scrape_jina(self, url: str, max_chars: int) -> str:
        try:
            async with httpx.AsyncClient(timeout=self.settings.http_timeout_seconds) as client:
                res = await client.get(
                    f"https://r.jina.ai/{url}",
                    headers={
                        "Authorization": f"Bearer {self.settings.jina_api_key}",
                        "Accept": "text/plain",
                        "X-Return-Format": "text",
                        "X-Timeout": str(int(self.settings.http_timeout_seconds)),
                    },
                )
                if res.status_code < 400:
                    return res.text[:max_chars]
        except Exception:
            return ""
        return ""

    async def _scrape_direct(self, url: str, max_chars: int) -> str:
        try:
            async with httpx.AsyncClient(
                timeout=self.settings.http_timeout_seconds,
                follow_redirects=True,
                headers={"User-Agent": "VendorHubBot/1.0 (+vendor discovery research)"},
            ) as client:
                res = await client.get(url)
                if res.status_code >= 400:
                    return ""
                html = res.text
        except Exception:
            return ""

        if trafilatura is not None:
            extracted = trafilatura.extract(html, include_links=True, include_tables=True) or ""
            if extracted.strip():
                return extracted[:max_chars]

        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        text = soup.get_text("\n", strip=True)
        return f"{title}\n{text}"[:max_chars]
