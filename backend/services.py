from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse

from .ai import Gemini, clean_candidate, fallback_queries
from .models import QueryPlan, SupplierCandidate
from .relevance import (
    StructuredIntent,
    extract_intent_deterministic,
    gate_candidates,
    merge_llm_intent,
    rank_results,
    select_top_results_for_extraction,
    structural_filter,
)
from .scraper import Scraper
from .search import SearchClient, classify_source, is_directory_domain, to_source
from .utils import dedupe, domain_from_url, now_iso, now_ms, vendor_id_from_domain, vendor_id_from_name


# ---------------------------------------------------------------------------
# Domains that are tender portals / listing aggregators — NOT actual suppliers
# ---------------------------------------------------------------------------
TENDER_AND_LISTING_DOMAINS: Set[str] = {
    "classictenders.com", "tendersinfo.com", "tenderspark.com", "tendersniper.com",
    "eprocure.gov.in", "gem.gov.in", "merx.com", "tenderspage.com", "biddetail.com",
    "govtenders.in", "ted.europa.eu", "boq.co.in", "globaltenders.com",
    "tenderbulletin.com", "infozest.in", "tenderdetail.com", "bidplus.in",
    "e-bidding.net", "e-tender.biz",
}

# Domains that are news / blog / article sites
NEWS_AND_BLOG_DOMAINS: Set[str] = {
    "blog.", "news.", "medium.com", "quora.com", "reddit.com", "businessinsider.com",
    "economictimes.com", "financialexpress.com", "livemint.com", "moneycontrol.com",
}


def is_tender_domain(domain: str) -> bool:
    clean = (domain or "").lower().removeprefix("www.")
    return any(clean == d or clean.endswith("." + d) for d in TENDER_AND_LISTING_DOMAINS) or "tender" in clean


def is_news_domain(domain: str) -> bool:
    clean = (domain or "").lower()
    return any(nd in clean for nd in NEWS_AND_BLOG_DOMAINS)


async def discover_suppliers(
    filters: Dict[str, Optional[str]],
    ai: Gemini,
    search: SearchClient,
    on_update=None,
) -> Dict[str, Any]:
    query = str(filters["query"]).strip()
    country = filters.get("country")
    industry = filters.get("industry")

    settings = search.settings

    # =====================================================================
    # STAGE 1: INTENT EXTRACTION (deterministic + LLM-enriched)
    # =====================================================================
    if on_update:
        await on_update({"status": "planning", "stage": "[Smart Search v3] Extracting structured intent from your query...", "progress": 5})

    # 1a. Deterministic intent extraction (instant, no API cost)
    intent = extract_intent_deterministic(query, country, industry)

    # 1b. LLM query plan (enriches intent with product synonyms, search queries)
    if on_update:
        await on_update({"status": "planning", "stage": "[Smart Search v3] AI is building a comprehensive search plan...", "progress": 10})
    plan = await ai.create_query_plan(query, country, industry)

    # Merge LLM output into deterministic intent
    intent = merge_llm_intent(intent, plan.model_dump())

    # Build search queries
    # Fix 1.1 — Build a MIXED query set: global (no country), region-specific,
    # and export-intent queries so multinational OEMs surface alongside local ones.
    normalized = normalize_product(plan.refinedQuery or query)

    global_queries: List[str] = []
    region_queries: List[str] = []
    export_queries: List[str] = []

    if country:
        # Region queries — plain country name in the query string only
        region_queries = [
            f"{normalized} manufacturer {country}",
            f"{normalized} supplier {country}",
            f"{normalized} exporter {country}",
        ]
        # Export / serving-region queries — capture multinationals that ship to or serve the target market
        export_queries = [
            f"{normalized} manufacturer exporting to {country}",
            f"{normalized} suppliers serving {country}",
            f"{normalized} global manufacturer {country} distributor",
        ]

    # Global queries carry no country so Google does not geo-bias results
    global_queries = [
        f"{normalized} manufacturer",
        f"{normalized} supplier",
        f"{normalized} OEM",
        f"{normalized} manufacturer official website",
        f"{normalized} suppliers list",
        f"{normalized} exporter",
        f"{normalized} marketplace",
        f"{normalized} government registry",
    ]

    # Fix 2.2 — Add one query per known global OEM so multinationals are always found
    oem_queries = [
        f"{oem} {normalized}"
        for oem in (getattr(plan, "knownOems", None) or [])
        if oem.strip()
    ]

    seed_queries = dedupe([
        *plan.searchQueries,          # LLM-generated queries come first
        *global_queries,
        *region_queries,
        *export_queries,
        *oem_queries,
        *fallback_queries(normalized),
    ])

    budget = settings.max_discovery_queries
    max_rounds = getattr(settings, "discovery_max_rounds", 3)
    saturation_min_new = getattr(settings, "discovery_saturation_min_new", 8)
    saturation_rate = getattr(settings, "discovery_saturation_rate", 0.12)
    rerank_top = getattr(settings, "discovery_rerank_top", 60)

    all_results: List[Dict[str, Any]] = []
    all_queries_used: List[str] = []
    supplier_map: Dict[str, Dict[str, Any]] = {}
    total_raw = 0

    # Build product_terms set from intent for Fix 2.3 (dynamic bad-start filter)
    product_terms_set: set = set(
        (getattr(intent, "product_terms", None) or []) +
        (plan.productTerms or [])
    )

    # =====================================================================
    # PHASE 3.1 — ITERATIVE AGENTIC DISCOVERY LOOP
    # Strategy: seed → extract → propose next queries → repeat until
    # new-vendor yield saturates OR hard query budget is exhausted.
    # =====================================================================
    round_queries = seed_queries[:budget]
    queries_remaining = budget

    for round_idx in range(max_rounds):
        if not round_queries or queries_remaining <= 0:
            break

        batch = round_queries[:queries_remaining]
        queries_remaining -= len(batch)
        all_queries_used.extend(batch)

        round_label = f"Round {round_idx + 1}/{max_rounds}"
        if on_update:
            await on_update({
                "status": "searching",
                "stage": f"[Smart Search v3] {round_label}: Running {len(batch)} queries (budget left: {queries_remaining})...",
                "progress": 15 + round_idx * 15,
                "queryPlan": plan.model_dump(),
            })

        # Execute search for this round's queries
        round_results = await search.search_many(batch, geo=None)
        total_raw += len(round_results)

        # De-duplicate across rounds
        seen_urls = {r.get("url") for r in all_results}
        new_results = [r for r in round_results if r.get("url") not in seen_urls]
        all_results.extend(new_results)

        # Apply structural filter + ranking to new results
        filtered = [r for r in new_results if not is_tender_domain(r.get("domain", "")) and not is_news_domain(r.get("domain", ""))]
        filtered = structural_filter(filtered, intent)

        if on_update:
            await on_update({
                "status": "filtering",
                "stage": f"[Smart Search v3] {round_label}: Filtering {len(new_results)} new results → {len(filtered)} kept...",
                "progress": 20 + round_idx * 15,
            })

        # =====================================================================
        # PHASE 3.2 — HYBRID RETRIEVAL: LEXICAL RANKING + DENSE EMBEDDINGS + RRF
        # =====================================================================
        filtered = await hybrid_rank_results(filtered, intent, ai, query)

        # Phase 4.3 — Listicle / directory-category harvesting
        listicle_pages = getattr(settings, "listicle_harvest_pages", 8)
        if listicle_pages > 0:
            listicle_candidates = await harvest_listicles(
                filtered, query, plan, ai, listicle_pages, product_terms_set, country
            )
            for raw in listicle_candidates:
                candidate = clean_candidate(raw)
                if candidate:
                    upsert_candidate(supplier_map, candidate, filtered, country, product_terms=product_terms_set)

        # LLM name extraction on top results
        top_for_extraction = select_top_results_for_extraction(filtered, max_to_extract=200)
        if on_update:
            await on_update({
                "status": "resolving",
                "stage": f"[Smart Search v3] {round_label}: Extracting vendor names from {len(top_for_extraction)} results...",
                "progress": 30 + round_idx * 15,
                "totalFound": total_raw,
            })

        vendors_before = len(supplier_map)
        ai_candidates = await ai.extract_supplier_names(top_for_extraction, plan)
        for raw in ai_candidates:
            candidate = clean_candidate(raw)
            if candidate:
                upsert_candidate(supplier_map, candidate, top_for_extraction, country, product_terms=product_terms_set)

        # Heuristic candidates
        for raw in heuristic_candidates(top_for_extraction, query, country, product_terms=product_terms_set):
            upsert_candidate(supplier_map, raw, top_for_extraction, country, product_terms=product_terms_set)

        vendors_after = len(supplier_map)
        new_vendor_count = vendors_after - vendors_before

        # Saturation check: stop early if yield has dried up
        if round_idx > 0:
            yield_rate = new_vendor_count / max(1, vendors_after)
            if new_vendor_count < saturation_min_new or yield_rate < saturation_rate:
                if on_update:
                    await on_update({
                        "status": "searching",
                        "stage": f"[Smart Search v3] Discovery saturated ({new_vendor_count} new vendors, {yield_rate:.0%} yield). Finishing.",
                        "progress": 70,
                    })
                break

        # Propose next-round queries from what we've found (agentic expansion)
        if round_idx < max_rounds - 1 and queries_remaining > 0:
            current_suppliers = list(supplier_map.values())
            next_qs = await ai.propose_next_queries(
                query, plan, current_suppliers, all_queries_used, round_idx
            )
            # Filter out already-used queries
            used_lower = {q.lower() for q in all_queries_used}
            round_queries = [q for q in next_qs if q.lower() not in used_lower]

    # =====================================================================
    # STAGE FINAL: POST-EXTRACTION RELEVANCE GATE + DEDUP
    # =====================================================================
    total_after_filter = len([r for r in all_results if not r.get("_hard_blocked")])
    top_results_count = len(all_results)

    if on_update:
        await on_update({"status": "scoring", "stage": f"[Smart Search v3] Applying relevance gate to {len(supplier_map)} candidates...", "progress": 85})

    suppliers = list(supplier_map.values())

    # Fix 1.2 — Merge duplicate candidates before filtering/ranking
    suppliers = merge_duplicate_candidates(suppliers)

    # Legacy post-filter
    suppliers = post_filter_suppliers(suppliers, plan)

    # New: Advanced relevance gate (scores each candidate against structured intent)
    suppliers = gate_candidates(suppliers, intent, min_score=25)

    # Phase 3.2 — LLM reranking of top candidates (cross-encoder style)
    if len(suppliers) > rerank_top:
        # Keep the top slice, rerank it with LLM, then append the rest
        top_slice = suppliers[:rerank_top]
        rest = suppliers[rerank_top:]
        top_slice = await llm_rerank_candidates(top_slice, query, plan, ai)
        suppliers = top_slice + rest
    else:
        suppliers = await llm_rerank_candidates(suppliers, query, plan, ai)

    suppliers = sorted(
        suppliers,
        key=lambda x: (-int(x.get("confidence", 0)), x["canonicalName"].lower()),
    )

    # Update plan with search statistics
    plan.totalSearchResults = total_raw
    plan.filteredSearchResults = total_after_filter
    plan.topRankedResults = top_results_count
    plan.algorithmVersion = "v3-agentic-hybrid"

    return {"queryPlan": plan.model_dump(), "suppliers": suppliers, "totalFound": total_raw}


# ---------------------------------------------------------------------------
# Phase 3.2 — Hybrid ranking: lexical + dense embeddings + RRF fusion
# ---------------------------------------------------------------------------

async def hybrid_rank_results(
    results: List[Dict[str, Any]],
    intent,
    ai: Gemini,
    query: str,
) -> List[Dict[str, Any]]:
    """
    Fuse lexical ranking (TF-IDF/weighted) with dense embeddings via
    Reciprocal Rank Fusion (RRF).

    Falls back gracefully to pure lexical if embeddings fail.
    """
    if not results:
        return results

    # 1. Lexical rank (already weighted by intent)
    lexical_ranked = rank_results(list(results), intent)
    lexical_order = {r.get("url"): i for i, r in enumerate(lexical_ranked)}

    # 2. Dense embedding rank (optional — falls back gracefully)
    dense_order: Dict[str, int] = {}
    try:
        texts = [
            f"{r.get('title', '')} {r.get('snippet', '')}".strip()[:512]
            for r in results
        ]
        cache_keys = [str(r.get("url", "")) for r in results]
        query_vec = await ai.embed_texts([query], cache_keys=["__query__:" + query])
        if query_vec:
            doc_vecs = await ai.embed_texts(texts, cache_keys=cache_keys)
            if doc_vecs and len(doc_vecs) == len(results):
                q = query_vec[0]
                scores = [_cosine(q, d) for d in doc_vecs]
                sorted_by_dense = sorted(
                    range(len(results)),
                    key=lambda i: scores[i],
                    reverse=True,
                )
                for rank, idx in enumerate(sorted_by_dense):
                    url = results[idx].get("url")
                    if url:
                        dense_order[url] = rank
    except Exception:
        pass  # Dense embedding failed — fall back to lexical only

    # 3. RRF fusion
    k = 60  # standard RRF constant
    rrf_scores: Dict[str, float] = {}
    for r in results:
        url = r.get("url") or ""
        lex_rank = lexical_order.get(url, len(results))
        dense_rank = dense_order.get(url, len(results))
        if dense_order:
            # Both signals available
            rrf_scores[url] = (1.0 / (k + lex_rank)) + (1.0 / (k + dense_rank))
        else:
            # Lexical only
            rrf_scores[url] = 1.0 / (k + lex_rank)

    results.sort(key=lambda r: rrf_scores.get(r.get("url") or "", 0.0), reverse=True)

    # Attach combined score for downstream use
    for r in results:
        r["_rrf_score"] = rrf_scores.get(r.get("url") or "", 0.0)

    return results


def _cosine(a: List[float], b: List[float]) -> float:
    """Dot product cosine similarity (vectors already normalised by Gemini)."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    return dot


# ---------------------------------------------------------------------------
# Phase 3.2 — LLM reranking of top candidate list
# ---------------------------------------------------------------------------

async def llm_rerank_candidates(
    candidates: List[Dict[str, Any]],
    query: str,
    plan,
    ai: Gemini,
) -> List[Dict[str, Any]]:
    """
    Use the LLM's rerank_search_results method to re-score candidates.
    Converts candidates to result-like dicts, reranks, then merges scores back.
    Silently returns the input unchanged on any error.
    """
    if len(candidates) < 4:
        return candidates

    # Convert candidates to search-result-like dicts for the reranker
    pseudo_results = [
        {
            "url": c.get("domain", "") or c.get("marketplaceUrl", ""),
            "title": c.get("canonicalName", ""),
            "snippet": (c.get("description") or "") + " " + (c.get("productFit") or ""),
            "domain": c.get("domain", ""),
        }
        for c in candidates
    ]

    try:
        score_map = await ai.rerank_search_results(query, plan, pseudo_results)
    except Exception:
        return candidates

    if not score_map:
        return candidates

    for c in candidates:
        url_key = c.get("domain", "") or c.get("marketplaceUrl", "")
        if url_key and url_key in score_map:
            llm_score = score_map[url_key]
            # Blend: 50% LLM rerank score + 50% existing confidence
            old_conf = c.get("confidence", 50)
            c["confidence"] = max(10, min(100, int(llm_score * 0.5 + old_conf * 0.5)))

    candidates.sort(key=lambda c: -c.get("confidence", 0))
    return candidates


# ---------------------------------------------------------------------------
# Phase 4.3 — Listicle & directory-category harvesting
# ---------------------------------------------------------------------------

_LISTICLE_TITLE_RE = re.compile(
    r"\b(?:top\s+\d+|best\s+\d+|\d+\s+(?:best|top)|list\s+of|complete\s+list|"
    r"leading\s+manufacturers|directory|category|suppliers?\s+list|"
    r"manufacturers?\s+in|vendors?\s+list)\b",
    re.I,
)

_LISTICLE_DOMAINS: set = {
    "indiamart.com", "tradeindia.com", "thomasnet.com", "kompass.com",
    "europages.com", "alibaba.com", "globalsources.com", "made-in-china.com",
    "exportersindia.com",
}


def _is_listicle(result: Dict[str, Any]) -> bool:
    """Return True if this result looks like a multi-vendor listing page."""
    title = str(result.get("title", "")).lower()
    url = str(result.get("url", "")).lower()
    domain = str(result.get("domain", "")).lower().removeprefix("www.")

    # B2B marketplace category pages
    if any(d in domain for d in _LISTICLE_DOMAINS):
        return True

    # Title pattern: "Top 15 ...", "Best 10 ...", "List of...", etc.
    if _LISTICLE_TITLE_RE.search(title):
        return True

    # URL patterns: /category/, /products/, /suppliers/
    if re.search(r"/(category|products?|suppliers?|manufacturers?|vendors?)/", url):
        return True

    return False


async def harvest_listicles(
    results: List[Dict[str, Any]],
    query: str,
    plan,
    ai: Gemini,
    max_pages: int,
    product_terms: set,
    country: Optional[str],
) -> List[Dict[str, Any]]:
    """
    Detect multi-vendor listing pages in search results, scrape them, and
    extract all vendor names.  Returns a flat list of raw candidate dicts.
    """
    from .scraper import Scraper
    settings_obj = ai.settings
    scraper = Scraper(settings_obj)

    listicle_results = [r for r in results if _is_listicle(r)][:max_pages]
    if not listicle_results:
        return []

    all_candidates: List[Dict[str, Any]] = []
    sem = asyncio.Semaphore(3)

    async def harvest_one(r: Dict[str, Any]) -> List[Dict[str, Any]]:
        url = str(r.get("url", ""))
        if not url:
            return []
        try:
            async with sem:
                content = await scraper.scrape_text(url, max_chars=14000)
            if len(content) < 200:
                return []
            return await ai.extract_supplier_names_from_page(url, content, query, plan)
        except Exception:
            return []

    batches = await asyncio.gather(*(harvest_one(r) for r in listicle_results))
    for batch in batches:
        for raw in batch:
            candidate = clean_candidate(raw)
            if candidate:
                all_candidates.append(candidate)

    return all_candidates


def post_filter_suppliers(suppliers: List[Dict[str, Any]], plan: QueryPlan) -> List[Dict[str, Any]]:
    """Remove clearly irrelevant suppliers based on heuristics."""
    capacity_spec = getattr(plan, "capacitySpec", None)
    exclude_industries = getattr(plan, "excludeIndustries", []) or []
    
    filtered = []
    for s in suppliers:
        domain = s.get("domain", "")
        
        # Remove tender portals
        if domain and is_tender_domain(domain):
            continue
        
        # Remove news sites
        if domain and is_news_domain(domain):
            continue
        
        # If there's a known relevance issue AND low confidence, lower confidence further
        issue = s.get("relevanceIssue", "")
        if issue and len(issue) > 5:
            s["confidence"] = max(s.get("confidence", 50) - 20, 10)
        
        filtered.append(s)
    
    return filtered


async def analyze_supplier(
    supplier: Dict[str, Any],
    query: str,
    ai: Gemini,
    search: SearchClient,
    scraper: Scraper,
    store,
) -> Dict[str, Any]:
    original_id = supplier.get("id") or vendor_id_from_name(supplier["canonicalName"])
    cached = await store.get_vendor(original_id)
    if cached:
        return {"profile": cached, "cached": True}

    sources = await discover_vendor_sources(supplier, query, search)
    official_domain = supplier.get("domain") or infer_official_domain(sources)
    final_id = vendor_id_from_domain(official_domain) if official_domain else original_id
    cached = await store.get_vendor(final_id)
    if cached:
        aliases = set(cached.get("aliases", []))
        aliases.add(original_id)
        cached["aliases"] = sorted(aliases)
        await store.save_vendor(cached)
        return {"profile": cached, "cached": True}

    pages: List[Dict[str, Any]] = []

    # --- Scrape official website ---
    if official_domain:
        evidence_urls = [s["url"] for s in sources if official_domain in s["url"]]
        pages.extend(await scraper.scrape_vendor_domain(official_domain, evidence_urls))

    # --- Scrape marketplace pages (IndiaMart, TradeIndia, Alibaba, etc.) ---
    marketplace_urls = [
        s["url"] for s in sources
        if s.get("label") in {"IndiaMart", "TradeIndia", "Alibaba", "ThomasNet", "Kompass", "Trustpilot", "Government Site", "Government Registry"}
    ][:5]
    # Also add any marketplace URL directly attached to the supplier candidate
    mp_url = supplier.get("marketplaceUrl") or ""
    if mp_url and mp_url not in marketplace_urls:
        marketplace_urls.insert(0, mp_url)

    for url in marketplace_urls:
        content = await scraper.scrape_text(url, max_chars=12000)
        if len(content) > 120:
            label = classify_source(url)["label"]
            page_type = "government" if "Government" in str(label) else "marketplace"
            pages.append({"url": url, "content": content[:12000], "fetchedAt": now_iso(), "pageType": page_type})

    # --- Try to find reviews from 3rd-party sites ---
    review_pages = await scrape_reviews(supplier["canonicalName"], query, search, scraper)
    pages.extend(review_pages)

    claims = []
    contact = {}
    certifications: set = set()
    all_products: List[str] = []
    reviews = []

    for page in pages:
        page["fetchedAt"] = page.get("fetchedAt") or ""
        content = page.get("content", "")
        for key, value in extract_regex_claims(content).items():
            if key == "contact_email":
                contact.setdefault("email", value)
            elif key == "contact_phone":
                contact.setdefault("phone", value)
            claims.append(make_claim(key, value, page["url"]))

        for raw in await ai.extract_claims(supplier["canonicalName"], content, page["url"], query):
            field = str(raw.get("field") or "fact").strip()
            value = str(raw.get("value") or "").strip()
            if not value:
                continue
            if field == "certifications":
                certifications.update(x.strip() for x in re.split(r"[,;/|]", value) if x.strip())
            elif field in ("product_name", "product_models"):
                # Collect all product names for the all-products list
                for prod in re.split(r"[,;/|]", value):
                    prod = prod.strip()
                    if prod and len(prod) > 2:
                        all_products.append(prod)
            elif field == "contact_email":
                contact.setdefault("email", value)
            elif field == "contact_phone":
                contact.setdefault("phone", value)
            elif field == "address":
                contact.setdefault("address", value)
            elif field == "reviews":
                reviews.append({"platform": classify_source(page["url"])["label"], "text": value, "url": page["url"]})
            claims.append(make_claim(field, value, page["url"], raw.get("confidence")))

    merged_claims = merge_claims(claims)
    founded = first_int(first_claim(merged_claims, "founded_year"))
    score = compute_score(sources, merged_claims, certifications, pages)

    # Find best product page URL (prefer the page that matches the query most closely)
    product_page_url = find_product_page_url(pages, query, official_domain)

    profile = {
        "id": final_id,
        "aliases": sorted(set([original_id, supplier.get("id", ""), vendor_id_from_name(supplier["canonicalName"])]) - {final_id, ""}),
        "canonicalName": supplier["canonicalName"],
        "domain": official_domain or "",
        "marketplaceUrl": supplier.get("marketplaceUrl") or "",
        "productPageUrl": product_page_url or "",
        "country": supplier.get("country"),
        "location": supplier.get("location"),
        "description": supplier.get("description"),
        "productFit": supplier.get("productFit"),
        "sources": dedupe_sources(sources),
        "scrapedPages": pages,
        "claims": merged_claims,
        "reviews": reviews[:10],
        "certifications": sorted(certifications),
        "contactInfo": contact,
        "employeeCount": first_claim(merged_claims, "employees"),
        "annualRevenue": first_claim(merged_claims, "annual_revenue"),
        "foundedYear": founded,
        "yearsInBusiness": 2026 - founded if founded else None,
        "allProducts": dedupe(all_products)[:30],
        "trustScore": score["overallReliability"],
        "scoreBreakdown": score,
        "updatedAt": now_ms(),
        "analysisQuery": query,
    }
    await store.save_vendor(profile)
    return {"profile": profile, "cached": False}


def find_product_page_url(pages: List[Dict[str, Any]], query: str, official_domain: Optional[str]) -> Optional[str]:
    """Find the most relevant product page URL from scraped pages."""
    query_terms = set(re.findall(r'\b\w+\b', query.lower()))
    best_url = None
    best_score = 0

    for page in pages:
        url = page.get("url", "")
        content = (page.get("content", "") or "").lower()
        url_lower = url.lower()

        score = 0
        # Prefer product pages
        if any(kw in url_lower for kw in ["product", "catalogue", "catalog", "bucket-elevator", "bucket_elevator"]):
            score += 5
        # Prefer marketplace pages with product-specific content
        if "indiamart" in url_lower or "tradeindia" in url_lower:
            score += 3
        # Score by query term matches in content
        matched_terms = sum(1 for term in query_terms if len(term) > 3 and term in content)
        score += matched_terms

        if score > best_score:
            best_score = score
            best_url = url

    return best_url


async def scrape_reviews(
    vendor_name: str,
    query: str,
    search: SearchClient,
    scraper: Scraper,
) -> List[Dict[str, Any]]:
    """Search for and scrape 3rd-party reviews/ratings for the vendor."""
    review_queries = [
        f'"{vendor_name}" review rating',
        f'"{vendor_name}" customer feedback',
        f'"{vendor_name}" trustpilot OR justdial OR indiamart review',
    ]
    try:
        results = await search.search_many(
            review_queries,
            country=None,
            max_queries=3,
            pages_per_query=1,
            results_per_page=5,
        )
        review_pages = []
        seen = set()
        for result in results[:6]:
            url = result.get("url", "")
            domain = result.get("domain", "")
            if not url or url in seen:
                continue
            # Only scrape review-type sites
            if any(site in domain for site in ["trustpilot", "justdial", "indiamart", "glassdoor", "ambitionbox"]):
                seen.add(url)
                content = await scraper.scrape_text(url, max_chars=8000)
                if len(content) > 100:
                    review_pages.append({
                        "url": url,
                        "content": content[:8000],
                        "fetchedAt": now_iso(),
                        "pageType": "review",
                    })
        return review_pages
    except Exception:
        return []


async def discover_vendor_sources(supplier: Dict[str, Any], query: str, search: SearchClient) -> List[Dict[str, Any]]:
    sources = [s for s in supplier.get("sources", [])]
    domain = supplier.get("domain")
    name = supplier["canonicalName"]
    official_queries = [f"site:{domain}", f"site:{domain} products", f"site:{domain} about", f"site:{domain} contact"] if domain else [
        f'"{name}" official website', f'"{name}" {query}', f'"{name}" manufacturer',
    ]
    evidence_queries = [
        f'"{name}" reviews', f'"{name}" certifications', f'"{name}" company profile',
        f'"{name}" indiamart', f'"{name}" tradeindia', f'"{name}" alibaba',
        f'"{name}" government registry', f'"{name}" {query} supplier',
        f'"{name}" rating feedback customer',
    ]
    results = await search.search_many(official_queries + evidence_queries, geo=None, max_queries=18, pages_per_query=1, results_per_page=10)
    seen = {s["url"] for s in sources if s.get("url")}
    for result in results:
        if result["url"] in seen:
            continue
        if domain and str(result["query"]).startswith("site:") and not str(result["domain"]).endswith(domain):
            continue
        seen.add(result["url"])
        sources.append(to_source(str(result["url"]), str(result.get("query") or "")))
    return sources[:36]


def upsert_candidate(
    target: Dict[str, Dict[str, Any]],
    raw: Dict[str, Any],
    results: List[Dict[str, Any]],
    country: Optional[str],
    product_terms: Optional[set] = None,
) -> None:
    raw["canonicalName"] = clean_company(str(raw.get("canonicalName") or ""))
    if not is_probable_supplier_name(raw["canonicalName"], raw.get("domain"), product_terms=product_terms):
        return
    domain = str(raw.get("domain") or "").lower().removeprefix("www.").strip()
    if domain and is_directory_domain(domain):
        domain = ""
    if domain and is_tender_domain(domain):
        return  # Skip tender sites entirely
    vendor_id = vendor_id_from_domain(domain) if domain else vendor_id_from_name(raw["canonicalName"])
    source_indexes = raw.get("sourceIndexes") or []
    sources = []
    for index in source_indexes:
        if 0 <= index < len(results):
            sources.append(to_source(str(results[index]["url"]), str(results[index].get("query") or "")))
    if not sources:
        for result in results:
            text = f"{result.get('title', '')} {result.get('snippet', '')}".lower()
            if raw["canonicalName"].lower() in text:
                sources.append(to_source(str(result["url"]), str(result.get("query") or "")))
                break

    # Find marketplace URL: if source is from IndiaMart/TradeIndia, store that URL
    marketplace_url = str(raw.get("marketplaceUrl") or "").strip()
    if not marketplace_url:
        for src in sources:
            src_url = src.get("url", "")
            if any(mp in src_url for mp in ["indiamart.com", "tradeindia.com", "alibaba.com"]):
                marketplace_url = src_url
                break

    item = {
        "id": vendor_id,
        "canonicalName": raw["canonicalName"],
        "domain": domain,
        "marketplaceUrl": marketplace_url,
        "country": raw.get("country") or country,
        "location": raw.get("location"),
        "description": raw.get("description"),
        "productFit": raw.get("productFit"),
        "confidence": int(raw.get("confidence") or 55),
        "relevanceIssue": raw.get("relevanceIssue"),
        "sources": sources,
    }
    existing = target.get(vendor_id)
    if not existing:
        target[vendor_id] = item
        return
    existing["confidence"] = max(existing["confidence"], item["confidence"])
    existing["sources"] = dedupe_sources(existing["sources"] + item["sources"])
    for key in ["domain", "country", "location", "description", "productFit", "marketplaceUrl"]:
        existing[key] = existing.get(key) or item.get(key)
    # Keep relevanceIssue only if both have it (don't keep minor issues)
    if existing.get("relevanceIssue") and item.get("relevanceIssue"):
        existing["relevanceIssue"] = existing["relevanceIssue"]
    else:
        existing["relevanceIssue"] = None


def heuristic_candidates(
    results: List[Dict[str, Any]],
    query: str,
    country: Optional[str],
    product_terms: Optional[set] = None,
) -> List[Dict[str, Any]]:
    candidates = []
    bad = re.compile(r"\b(best|top|list|price|cost|suppliers?|manufacturers?|exporters?|directory|marketplace|tender|tenders?)\b", re.I)
    suffix = re.compile(r"\b(pvt\.?\s*ltd\.?|private limited|ltd\.?|limited|inc\.?|llc|llp|gmbh|s\.?a\.?|corp\.?|corporation|industries|engineering|systems|equipment|technologies|automation|conveyors?)\b", re.I)
    for i, result in enumerate(results):
        domain = str(result.get("domain") or "")
        # Skip tender and news domains
        if is_tender_domain(domain) or is_news_domain(domain):
            continue
        title = str(result.get("title") or "")
        snippet = str(result.get("snippet") or "")
        text = f"{title} {snippet}"
        parts = [p.strip() for p in re.split(r"\s+[|–—-]\s+|»", title) if p.strip()]
        if domain and not is_directory_domain(domain):
            name = clean_title(parts[-1] if parts else title, domain)
            candidates.append({"canonicalName": name, "domain": domain, "country": country, "description": result.get("snippet"), "confidence": 58, "sourceIndexes": [i]})

        for match in re.findall(r"([A-Z][A-Za-z0-9&.,' -]{2,90}?)\s+-\s+Offering\b", text):
            part = re.split(r"\.\.\.|\||»", match)[-1].strip()
            if suffix.search(part) and not bad.search(part):
                candidates.append({"canonicalName": clean_company(part), "domain": "", "country": country, "description": result.get("snippet"), "confidence": 62, "sourceIndexes": [i]})

        company_matches = re.findall(
            r"([A-Z][A-Za-z0-9&.,' -]{2,90}\b(?:Pvt\.?\s*Ltd\.?|Private Limited|Ltd\.?|Limited|Industries|Engineering|Systems|Equipment|Technologies|Automation|Conveyors?|Inc\.?|LLC|GmbH|Corporation)\b)",
            text,
        )
        for part in parts + company_matches:
            if suffix.search(part) and not bad.search(part):
                candidates.append({"canonicalName": clean_company(part), "domain": "", "country": country, "description": result.get("snippet"), "confidence": 52, "sourceIndexes": [i]})
    return [c for c in candidates if is_probable_supplier_name(c["canonicalName"], c.get("domain"), product_terms=product_terms)]


def normalize_product(query: str) -> str:
    return re.sub(r"^(find|show me|search for|top|best)\s+", "", query, flags=re.I).strip()


def clean_title(title: str, domain: str) -> str:
    clean = re.sub(r"\b(official website|home|homepage|products?|services?|about us)\b", "", title, flags=re.I).strip(" -|")
    if len(clean) < 3 or not re.search(r"[A-Za-z]", clean) or re.search(r"\b(manufacturers?|suppliers?|exporters?|guide|comparison|pdf|article|blog)\b", clean, re.I):
        clean = domain.split(".")[0].replace("-", " ").title()
    return clean_company(clean)


def clean_company(name: str) -> str:
    clean = re.sub(r"\s+", " ", name).strip(" ,.-|")
    clean = re.sub(r"\s+-\s+Offering\b.*$", "", clean, flags=re.I).strip(" ,.-|")
    clean = re.sub(r"\b(?:offering|manufacturer|supplier|exporter)\b.*$", "", clean, flags=re.I).strip(" ,.-|")
    clean = re.sub(r"^(?:we at|by)\s+", "", clean, flags=re.I).strip(" ,.-|")
    # Strip marketplace name prefixes (e.g. "IndiaMART Acme Corp" -> "Acme Corp")
    clean = re.sub(
        r"^(?:IndiaMART|IndiaMart|Indiamart|INDIAMART|TradeIndia|Tradeindia|"
        r"Alibaba|ALIBABA|JustDial|Justdial|Amazon|AMAZON|ExportersIndia)\s+",
        "", clean, flags=re.I,
    ).strip(" ,.-|")
    # Strip marketplace name suffixes
    clean = re.sub(
        r"\s*[-–—]\s*(?:IndiaMART|IndiaMart|TradeIndia|Alibaba|JustDial|Amazon|ExportersIndia)\.?\s*$",
        "", clean, flags=re.I,
    ).strip(" ,.-|")
    # Remove Hindi/Devanagari text in parentheses (e.g. "(बकेट कन्वेयर, दिल्ली)")
    clean = re.sub(r"\s*\([^)]*[\u0900-\u097F][^)]*\)\s*", " ", clean).strip(" ,.-|")
    # Remove standalone Devanagari words
    clean = re.sub(r"[\u0900-\u097F]+", "", clean).strip(" ,.-|")
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def is_probable_supplier_name(
    name: str,
    domain: Optional[str] = None,
    product_terms: Optional[set] = None,
) -> bool:
    """Return True if *name* looks like a real company name (ORG entity).

    Issue 2 Fix - Strictly distinguishes ORG (company) entities from PRODUCT entities.
    Rejects pure product names like "Chain Bucket Conveyor", "[PDF] Bucket Elevators",
    "China inclined bucket elevator conveyor factory", "Meter Capacity50-100 tph" etc.

    Fix 2.3 - The bad-start reject list is now driven by the caller-supplied
    product_terms (from the query-plan intent) instead of hard-coded
    bucket-elevator / conveyor words.  A static fallback set is kept so the
    function remains safe when called without context.
    """
    clean = clean_company(name)
    if len(clean) < 3 or len(clean) > 120 or not re.search(r"[A-Za-z]", clean):
        return False
    if re.fullmatch(r"(?:19|20)\d{2}.*", clean):
        return False

    # Issue 2 Fix: Reject names starting with "[PDF]" - these are document titles, not companies
    if re.match(r"^\[PDF\]", clean, re.I):
        return False

    # Issue 2 Fix: Reject pure capacity/spec strings like "Meter Capacity50-100 tph"
    if re.search(r"\b\d+[-]\d+\s*(?:tph|t/h|ton|tons|kg|mt|m3)\b", clean, re.I) and len(clean.split()) < 5:
        return False

    # Issue 2 Fix: Reject names starting with geo/descriptor + product (no company suffix token)
    geo_product_start = re.compile(
        r"^(?:china|india|indian|chinese|german|american|global|international|local|"
        r"industrial|automatic|automated|inclined|vertical|horizontal|z-type|heavy|light|"
        r"mini|small|large|high.capacity|low.cost|portable|mobile|electric|hydraulic)\s+",
        re.I
    )
    if geo_product_start.match(clean):
        has_company_token = bool(re.search(
            r"\b(?:engineering|industries|pvt|ltd|limited|inc|llc|corp|corporation|group|"
            r"systems|technologies|equipments?|machinery|solutions|enterprises?|traders?|"
            r"co\b|gmbh|s\.a\.|plc|fabricators?)\b",
            clean, re.I
        ))
        if not has_company_token:
            return False

    # Dynamic bad-start terms from the current query product vocabulary
    dynamic_terms: set = set()
    if product_terms:
        for term in product_terms:
            # Only use short, specific terms (1-3 words) to avoid over-rejection
            words = term.lower().split()
            if len(words) <= 3:
                dynamic_terms.add(re.escape(term.lower()))

    # Build bad-start pattern
    always_bad = (
        r"top|best|list|guide|comparison|pdf|is \d|when|what|why|how"
        r"|we are|with |unit\b|ton\b|type\b|tender\b"
        r"|capacity|conveyor type|belt type|chain type"
    )
    dynamic_part = "|".join(sorted(dynamic_terms)) if dynamic_terms else ""
    pattern_parts = always_bad + ("|" + dynamic_part if dynamic_part else "")
    bad_start = re.compile(r"^(?:" + pattern_parts + r")", re.I)
    if bad_start.search(clean):
        return False

    # Reject names that are just marketplace platform names
    if re.search(r"\b(?:indiamart|tradeindia|justdial|facebook|instagram)\b", clean, re.I):
        return False

    # Reject names with too many generic words and no company suffix
    # Use dynamic product_terms vocabulary; fall back to a minimal generic set
    generic_product_words: set
    if product_terms:
        generic_product_words = {t.lower() for t in product_terms if len(t.split()) == 1}
    else:
        generic_product_words = {"bucket", "elevator", "conveyor", "screen", "crusher",
                                  "feeder", "mill", "dryer", "kiln", "pump", "valve"}

    # Extend with structural/product adjective words that never appear alone in company names
    always_generic = {"inclined", "vertical", "horizontal", "automatic", "automated", "z-type",
                      "heavy", "light", "mini", "small", "large", "high", "capacity", "speed",
                      "chain", "belt", "bucket", "elevator", "conveyor", "type", "model",
                      "portable", "mobile", "electric", "hydraulic", "industrial", "commercial",
                      "pusher", "bag", "automated", "Z-type", "Z", "screw", "drag", "flight",
                      "pan", "plate", "apron", "roller", "gravity"}
    generic_product_words = generic_product_words | {g.lower() for g in always_generic}

    words = clean.split()
    if len(words) > 12 and not domain:
        return False
    # If name is purely product words with no proper noun, reject
    lower_words = [w.lower().rstrip(".,") for w in words]
    if all(w in generic_product_words or len(w) <= 2 for w in lower_words) and len(words) > 1:
        return False

    # Reject "Meter Capacity..." style strings: starts with dimension/capacity units
    if re.match(r"^(?:meter|metre|kg|tph|capacity|speed|power|voltage|rpm)", clean, re.I):
        return False

    return True


# ---------------------------------------------------------------------------
# Fix 1.2 — Vendor-level de-duplication helpers
# ---------------------------------------------------------------------------

_LEGAL_SUFFIX_RE = re.compile(
    r"\s*\b(?:pvt\.?\s*ltd\.?|private limited|limited|ltd\.?|inc\.?|llc|llp|gmbh|s\.?a\.?"
    r"|corp\.?|corporation|co\.?|group|india|international|industries|engineering|systems)"
    r"\b\s*$",
    re.I,
)


def _normalize_for_dedup(name: str) -> str:
    """Return a lowercase, stripped, suffix-removed token string for fuzzy matching."""
    s = name.lower().strip()
    # Remove legal suffixes iteratively until none remain
    prev = None
    while prev != s:
        prev = s
        s = _LEGAL_SUFFIX_RE.sub("", s).strip(" ,.-")
    # Remove punctuation and collapse whitespace
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _domain_root(domain: str) -> str:
    """Return the registrable domain root (e.g. 'acme' from 'acme.co.in')."""
    if not domain:
        return ""
    parts = domain.lower().removeprefix("www.").split(".")
    # Skip common 2LD suffixes: co.in, com.cn, com.au, etc.
    if len(parts) >= 3 and parts[-2] in {"co", "com", "net", "org", "gov", "edu"}:
        return parts[-3]
    return parts[0] if parts else ""


def _name_similarity(a: str, b: str) -> float:
    """Return a 0-1 similarity score between two normalized names.

    Uses a simple token-overlap (Jaccard) coefficient which is sufficient and
    dependency-free.  Values >= 0.6 are treated as the same vendor.
    """
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    set_a = set(a.split())
    set_b = set(b.split())
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union else 0.0


def merge_duplicate_candidates(
    suppliers: List[Dict[str, Any]],
    name_threshold: float = 0.6,
) -> List[Dict[str, Any]]:
    """Cluster suppliers that refer to the same company and merge each cluster.

    Two candidates are considered the same vendor when **either**:
    - Their domain roots match (non-empty), OR
    - Their normalised names have token-Jaccard similarity >= ``name_threshold``.

    Within each cluster, the merge picks:
    - The best canonical name (longest real name, preferring the domain-keyed
      candidate which usually has the proper company name).
    - The real domain (over empty).
    - The highest confidence.
    - The union of all sources (deduped by URL).
    - The best available description / productFit / country / location.
    """
    if not suppliers:
        return suppliers

    normalized_names = [_normalize_for_dedup(s["canonicalName"]) for s in suppliers]
    domain_roots = [_domain_root(s.get("domain", "") or "") for s in suppliers]

    # Union-Find for clustering
    parent = list(range(len(suppliers)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for i in range(len(suppliers)):
        for j in range(i + 1, len(suppliers)):
            # Domain-root match (non-empty domains that match)
            dr_i, dr_j = domain_roots[i], domain_roots[j]
            if dr_i and dr_j and dr_i == dr_j:
                union(i, j)
                continue
            # Domain-root matches first token of the other vendor's normalized name
            # e.g. domain "aeshaconveyors.com" (root "aeshaconveyors") vs
            #      name "aesha conveyors..." (first token "aesha") — check if the
            #      domain root *starts with* the first significant token and vice-versa.
            ni_first = normalized_names[i].split()[0] if normalized_names[i] else ""
            nj_first = normalized_names[j].split()[0] if normalized_names[j] else ""
            if dr_i and nj_first and len(nj_first) >= 4 and (
                dr_i.startswith(nj_first) or nj_first.startswith(dr_i[:6])
            ):
                union(i, j)
                continue
            if dr_j and ni_first and len(ni_first) >= 4 and (
                dr_j.startswith(ni_first) or ni_first.startswith(dr_j[:6])
            ):
                union(i, j)
                continue
            # Name similarity match (token Jaccard)
            if _name_similarity(normalized_names[i], normalized_names[j]) >= name_threshold:
                union(i, j)

    # Group by cluster root
    clusters: Dict[int, List[int]] = {}
    for i in range(len(suppliers)):
        root = find(i)
        clusters.setdefault(root, []).append(i)

    merged: List[Dict[str, Any]] = []
    for indices in clusters.values():
        if len(indices) == 1:
            merged.append(suppliers[indices[0]])
            continue

        # Pick the "best" representative from the cluster
        group = [suppliers[i] for i in indices]
        # Prefer candidates that have a real domain (domain-keyed = more authoritative)
        group.sort(key=lambda s: (0 if s.get("domain") else 1, -s.get("confidence", 0)))
        base = dict(group[0])  # shallow copy of best candidate

        for other in group[1:]:
            # Upgrade confidence
            base["confidence"] = max(base["confidence"], other.get("confidence", 0))
            # Fill missing fields from other candidates
            for key in ("domain", "country", "location", "description", "productFit", "marketplaceUrl"):
                if not base.get(key) and other.get(key):
                    base[key] = other[key]
            # Merge sources
            base["sources"] = dedupe_sources((base.get("sources") or []) + (other.get("sources") or []))
            # Clear relevanceIssue if any duplicate had none (cleaner signal)
            if not other.get("relevanceIssue"):
                base["relevanceIssue"] = None

        # Re-derive the ID from the real domain if we now have one
        if base.get("domain"):
            base["id"] = vendor_id_from_domain(base["domain"])
        merged.append(base)

    return merged


def infer_official_domain(sources: List[Dict[str, Any]]) -> str:
    for source in sources:
        if source.get("label") == "Official Site":
            domain = domain_from_url(str(source["url"]))
            if domain and not is_directory_domain(domain):
                return domain
    return ""


def make_claim(field: str, value: str, url: str, confidence: Optional[str] = None) -> Dict[str, Any]:
    info = classify_source(url)
    conf = "likely" if confidence in ("high", "likely") else "unverified"
    return {"field": field, "value": value[:1000], "sourceUrl": url, "sourceLabel": info["label"], "confidence": conf, "agreementCount": 1, "totalSources": 1}


def extract_regex_claims(content: str) -> Dict[str, str]:
    claims = {}
    email = re.search(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", content, re.I)
    phone = re.search(r"(?:\+?\d[\d\s().-]{7,}\d)", content)
    if email:
        claims["contact_email"] = email.group(0)
    if phone:
        claims["contact_phone"] = phone.group(0)
    return claims


def merge_claims(claims: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}
    for claim in claims:
        key = f"{claim['field']}:{claim['value'].lower()[:160]}"
        if key not in merged:
            merged[key] = claim
        else:
            merged[key]["agreementCount"] += 1
            merged[key]["totalSources"] += 1
            merged[key]["confidence"] = "verified" if merged[key]["agreementCount"] >= 3 else "likely"
    return list(merged.values())


def first_claim(claims: List[Dict[str, Any]], field: str) -> Optional[str]:
    for claim in claims:
        if claim.get("field") == field:
            return str(claim.get("value"))
    return None


def first_int(value: Optional[str]) -> Optional[int]:
    if not value:
        return None
    match = re.search(r"\b(18|19|20)\d{2}\b", value)
    return int(match.group(0)) if match else None


def compute_score(sources: List[Dict[str, Any]], claims: List[Dict[str, Any]], certs: set, pages: List[Dict[str, Any]]) -> Dict[str, int]:
    """
    Phase 4.1 — Confidence from cross-source agreement.

    A vendor's score rises with the number of *independent* corroborating
    sources (own site + marketplace + directory + news), weighted by tier.
    This replaces the flat "everything scores 58-62%" pattern.
    """
    verified = sum(1 for c in claims if c.get("confidence") == "verified")
    likely = sum(1 for c in claims if c.get("confidence") == "likely")
    high_sources = sum(1 for s in sources if s.get("tier") == "high")
    med_sources = sum(1 for s in sources if s.get("tier") == "medium-high")
    low_sources = sum(1 for s in sources if s.get("tier") not in ("high", "medium-high"))

    # Phase 4.1 — Count independent source TYPES (not just total count)
    source_types: set = set()
    for s in sources:
        label = str(s.get("label", "")).lower()
        if "official" in label or "website" in label:
            source_types.add("official")
        elif "indiamart" in label or "tradeindia" in label or "alibaba" in label:
            source_types.add("marketplace")
        elif "government" in label or "registry" in label:
            source_types.add("government")
        elif "trustpilot" in label or "review" in label or "justdial" in label:
            source_types.add("review")
        elif "thomasnet" in label or "kompass" in label or "europages" in label:
            source_types.add("directory")
        elif "linkedin" in label:
            source_types.add("professional")
        elif "d&b" in label or "dnb" in label:
            source_types.add("firmographic")

    # Cross-source agreement bonus: more independent types = more reliable
    cross_source_bonus = min(40, len(source_types) * 10)

    # Weight-based source score with cross-source bonus
    source_score = min(100, high_sources * 18 + med_sources * 9 + low_sources * 2 + cross_source_bonus)

    # Claims: verified claims (corroborated by 3+ sources) are most valuable
    cross_verified = sum(1 for c in claims if c.get("agreementCount", 1) >= 3)
    claim_score = min(100, cross_verified * 20 + verified * 12 + likely * 5 + len(claims))

    cert_score = min(100, len(certs) * 20)
    scrape_score = min(100, len(pages) * 8)

    # Weight distribution: source quality/diversity (35%) + claim evidence (35%)
    # + certifications (15%) + scrape depth (15%)
    overall = round(source_score * 0.35 + claim_score * 0.35 + cert_score * 0.15 + scrape_score * 0.15)

    return {
        "verifiedClaims": min(100, cross_verified * 20 + verified * 10),
        "sourceCount": source_score,
        "reviewScore": min(100, 50 + len([s for s in sources if "review" in str(s.get("label", "")).lower()]) * 15),
        "certificationScore": cert_score,
        "crossSourceAgreement": cross_source_bonus,
        "independentSourceTypes": len(source_types),
        "overallReliability": overall,
    }


def dedupe_sources(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for source in sources:
        url = source.get("url")
        if url and url not in seen:
            seen.add(url)
            out.append(source)
    return out
