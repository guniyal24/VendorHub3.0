from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Dict, List, Optional

import httpx

from .config import Settings
from .models import QueryPlan
from .utils import clamp_int, dedupe


class Gemini:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._embedding_cache: Dict[str, List[float]] = {}

    async def call_json(self, prompt: str, model: str, max_tokens: int = 8192, temperature: float = 0.1) -> Any:
        if not self.settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
            },
        }
        async with httpx.AsyncClient(timeout=self.settings.http_timeout_seconds) as client:
            res = await client.post(url, params={"key": self.settings.gemini_api_key}, json=payload)
            res.raise_for_status()
        text = res.json().get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
        return parse_json(text)

    async def embed_texts(self, texts: List[str], cache_keys: Optional[List[str]] = None) -> List[List[float]]:
        """Return Gemini embeddings for texts, caching by caller-provided keys.

        Discovery falls back to lexical ranking if this returns an empty list,
        so transient embedding failures should not break the app.
        """
        if not self.settings.gemini_api_key or not self.settings.enable_embeddings:
            return []
        if not texts:
            return []

        keys = cache_keys or texts
        vectors: List[Optional[List[float]]] = [None] * len(texts)
        missing: List[tuple[int, str, str]] = []
        for i, (text, key) in enumerate(zip(texts, keys)):
            cached = self._embedding_cache.get(key)
            if cached is not None:
                vectors[i] = cached
            else:
                missing.append((i, text[:1800], key))

        if missing:
            try:
                for offset in range(0, len(missing), 32):
                    chunk = missing[offset : offset + 32]
                    embedded = await self._embed_batch([text for _, text, _ in chunk])
                    for (idx, _, key), vector in zip(chunk, embedded):
                        self._embedding_cache[key] = vector
                        vectors[idx] = vector
            except Exception:
                return []

        complete = [v for v in vectors if v is not None]
        return complete if len(complete) == len(texts) else []

    async def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        model = self.settings.gemini_model_embedding
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
        payload = {
            "requests": [
                {
                    "model": f"models/{model}",
                    "content": {"parts": [{"text": text}]},
                    "taskType": "RETRIEVAL_DOCUMENT",
                }
                for text in texts
            ]
        }
        async with httpx.AsyncClient(timeout=self.settings.http_timeout_seconds) as client:
            res = await client.post(url, params={"key": self.settings.gemini_api_key}, json=payload)
            res.raise_for_status()
        data = res.json()
        return [
            [float(x) for x in item.get("values", [])]
            for item in data.get("embeddings", [])
            if item.get("values")
        ]

    async def create_query_plan(self, query: str, country: Optional[str], industry: Optional[str]) -> QueryPlan:
        prompt = f"""You are a senior B2B sourcing analyst with expertise in industrial procurement. Convert the user's sourcing request into a comprehensive, SMART supplier-discovery search plan.

User query: "{query}"
Target market / delivery region: "{country or ''}"
Industry sector: "{industry or ''}"

CRITICAL RULES — READ CAREFULLY:

1. CAPACITY / SIZE PARSING:
   - Parse any capacity/size specification (e.g. "150 tph", "100 ton/hr", "500 kg/h", "200 mm").
   - Every search query MUST include this specification so we only find suppliers who can actually match that capacity.
   - DO NOT generate queries that will return suppliers of very low capacities (e.g. 2 TPH, 5 TPH equipment) when user needs 150 TPH.
   - If capacity is "150 TPH", acceptable range is roughly 60-450 TPH — NOT 2-10 TPH.

2. INDUSTRY EXPANSION + EXCLUSION:
   - If the query mentions an industry (e.g. "mineral"), expand to closely related industries ONLY:
     mineral → mining, mineral processing, cement, aggregate, quarry, metallurgical, metal, steel, beneficiation
     chemical → pharmaceutical, petrochemical, fertilizer, polymer
     food → grain, flour, dairy, beverage (but NOT if the product is industrial like bucket elevators)
   - EXCLUDE purely agricultural/food/agro suppliers if product is clearly industrial/heavy equipment.
   - EXCLUDE medical/healthcare if product is clearly industrial.

3. PRODUCT SYNONYMS:
   - Identify ALL technical synonyms and alternate product names.
   - Example: "bucket elevator" → "bucket conveyor", "vertical conveyor", "chain bucket elevator", "belt bucket elevator"
   - Include the exact product name AND variations.

4. QUERY GENERATION — GLOBAL + REGION MIX (CRITICAL for finding multinationals):
   - Generate 20-30 varied Google-style queries covering THREE categories:

   a) GLOBAL queries (no country — these surface international/multinational OEMs):
      - "{{product}} manufacturer" — no country appended
      - "{{product}} OEM global"
      - "top {{product}} manufacturers worldwide"
      - "{{product}} site:thomasnet.com", "{{product}} site:kompass.com", "{{product}} site:europages.com"
      - One query per well-known global brand you can name for this product type
        (e.g. for bucket elevators: "BEUMER Group bucket elevator", "Aumund bucket elevator", etc.)

   b) REGION queries (country in the query text, captures local suppliers AND multinationals with local pages):
      - "{{product}} manufacturer {{country}}" (if country provided)
      - "{{product}} supplier {{country}}"
      - "{{product}} site:indiamart.com", "{{product}} site:tradeindia.com" (if India)

   c) EXPORT / SERVING-REGION queries (captures multinationals that serve the target market):
      - "{{product}} manufacturer exporting to {{country}}"
      - "{{product}} global manufacturer {{country}} distributor"
      - "{{product}} international supplier serving {{country}}"

   DO NOT generate queries that will return tender portals, listing sites, news sites, job boards, or academic papers.
   Include negative search operators where helpful: e.g. "-tender -bid -recruitment"

5. KNOWN OEM ENUMERATION:
   - List up to 10 well-known global brand names for this product category.
   - For each brand, emit a brand-specific query: "<Brand> {{product}} manufacturer" or "<Brand> {{product}} <capacity>".
   - This ensures multinationals appear even if generic queries miss them.

Return only JSON:
{{
  "refinedQuery": "precise sentence describing what supplier names must be found, including capacity spec",
  "targetMarket": "country or region",
  "intent": "short sourcing intent",
  "capacitySpec": "extracted capacity if any, e.g. '150 TPH' or null",
  "industryExpansion": ["related industry terms to include"],
  "excludeIndustries": ["industries to exclude from results"],
  "productTerms": ["normalized product and synonym terms"],
  "productSynonyms": ["alternate names for the exact same product — technical synonyms"],
  "knownOems": ["up to 10 well-known global brand/OEM names for this product category"],
  "searchQueries": ["queries — each MUST include capacity spec if provided; include global, region, and export queries as described"]
}}"""
        try:
            data = await self.call_json(prompt, self.settings.gemini_model_query, max_tokens=8192)
            return QueryPlan(
                originalQuery=query,
                refinedQuery=str(data.get("refinedQuery") or query),
                targetMarket=data.get("targetMarket") or country,
                intent=str(data.get("intent") or "Find relevant suppliers"),
                productTerms=[str(x) for x in data.get("productTerms", [])][:12] or [query],
                productSynonyms=[str(x) for x in data.get("productSynonyms", [])][:10],
                knownOems=[str(x) for x in (data.get("knownOems") or [])][:10],
                searchQueries=[str(x) for x in data.get("searchQueries", [])][:30] or fallback_queries(query),
                capacitySpec=str(data.get("capacitySpec") or "") or None,
                industryExpansion=[str(x) for x in (data.get("industryExpansion") or [])],
                excludeIndustries=[str(x) for x in (data.get("excludeIndustries") or [])],
                intentExtracted=True,
            )
        except Exception:
            return QueryPlan(
                originalQuery=query,
                refinedQuery=query,
                targetMarket=country,
                intent="Find relevant suppliers",
                productTerms=[query],
                searchQueries=fallback_queries(query),
            )

    async def extract_supplier_names(self, results: List[Dict[str, Any]], plan: QueryPlan) -> List[Dict[str, Any]]:
        chunk_size = 70
        chunks = [(offset, results[offset : offset + chunk_size]) for offset in range(0, len(results), chunk_size)]
        sem = asyncio.Semaphore(3)

        capacity_spec = getattr(plan, "capacitySpec", None) or ""
        exclude_industries = getattr(plan, "excludeIndustries", []) or []

        async def one_chunk(offset: int, chunk: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            chunk = results[offset : offset + chunk_size]
            evidence = [
                {"index": offset + i, "title": r.get("title"), "url": r.get("url"), "snippet": r.get("snippet")}
                for i, r in enumerate(chunk)
            ]
            # Fix 2.1 — Capacity ranges: a vendor whose range INCLUDES the
            # target capacity is valid even if the range starts low.
            capacity_rule = f"""- The user needs: {capacity_spec}.
  * A vendor is VALID if their stated capacity RANGE includes the target (e.g. "10–500 TPH" covers a 150 TPH requirement).
  * Only DOWN-RANK (confidence < 40) or EXCLUDE a vendor when their MAXIMUM stated capacity is clearly below the requirement.
  * If a snippet says "up to 500 TPH" or "10–300 TPH" and the user needs 150 TPH, that vendor should be INCLUDED at normal confidence.
  * If a snippet states only a low figure like "2 TPH" or "5 TPH" with no range, and user needs 150 TPH, set confidence < 40 and flag relevanceIssue.
  * When capacity is ambiguous or not mentioned, include the vendor at normal confidence and leave relevanceIssue empty.""" if capacity_spec else ""

            exclude_rule = f"- EXCLUDE suppliers that are purely in these industries: {', '.join(exclude_industries)}" if exclude_industries else ""

            tender_rule = """- EXCLUDE entries that are tender portals, listing/directory sites, news articles, or government tender pages.
  Examples to EXCLUDE: classictenders.com, tendersinfo.com, eprocure.gov.in, any site with "tenders" in the URL."""

            prompt = f"""You are a smart B2B sourcing AI. Extract REAL supplier/manufacturer/vendor company names from these ALREADY-FILTERED search results.

Task: "{plan.refinedQuery}"
Target market: "{plan.targetMarket or 'global'}"

IMPORTANT CONTEXT: These search results have already been pre-filtered and ranked by a relevance algorithm.
The results are ordered by relevance score (most relevant first).
Your job is to extract COMPANY NAMES (ORG entities) that are ACTUAL manufacturers/suppliers of the requested product.

COMPANY NAME EXTRACTION RULES (Issue 2 Fix):
- CRITICAL: Extract the ORGANIZATION NAME (company/manufacturer), NOT the product name.
- A company name typically contains: "Engineering", "Industries", "Ltd", "Pvt Ltd", "Inc", "Corp", "Group", "Systems", "Technologies", "GmbH", "Co.", or a proper noun.
- REJECT names that are purely product descriptions: e.g. "Chain Bucket Conveyor", "Automated Conveyor", "Bag Pusher Belt Conveyor", "[PDF] Bucket Elevators", "China inclined bucket elevator conveyor factory".
- If the page title is a product name, look INSIDE the snippet for the actual company: "Brand: X", "by X Engineering", "X is one of the leading", "Manufacturer: X", "Supplied by X".
- If you can only find a product name but not a company name, extract the domain root as the company name (e.g. toupack.com → "Toupack") — but mark confidence as 40.
- If NO company name can be resolved at all (pure product page with no company info), SKIP that result entirely.
- For marketplace listings (IndiaMart, TradeIndia, Alibaba): the SELLER name inside the listing is the company — not the platform name, not the product name.

STRICT FILTERING RULES:
{capacity_rule}
{exclude_rule}
{tender_rule}
- Do NOT return marketplace/directory platform names themselves (IndiaMart, Alibaba, TradeIndia, JustDial, etc.)
- Do NOT invent names not present in the evidence.
- For IndiaMart/TradeIndia results: extract the ACTUAL company name AND store the marketplace URL in marketplaceUrl field.
- If capacity is mentioned in the snippet that is WAY below the user's requirement, mark relevanceIssue clearly.
- If a result is about a completely DIFFERENT product (e.g. user wants bucket elevator but result is about rice mill), skip it entirely.
- If a result is clearly a tender listing, news, blog, job posting, or academic paper — skip it entirely.
- ONLY include companies that are plausibly manufacturers or suppliers of the EXACT product requested.

Evidence:
{json.dumps(evidence, ensure_ascii=False)}

Return only JSON array:
[
  {{
    "canonicalName": "COMPANY name (ORG entity, NOT product name)",
    "productName": "product name extracted from title if different from company name",
    "domain": "official-domain.com if visible, else empty string",
    "marketplaceUrl": "full URL of the marketplace page (indiamart/tradeindia) if that is where we found them",
    "country": "country if evident",
    "location": "city/state if evident",
    "description": "evidence-based note about what they sell, including capacity if mentioned",
    "productFit": "why it fits or doesn't fit the capacity/industry requirement",
    "confidence": 80,
    "sourceIndexes": [0],
    "relevanceIssue": "describe any capacity mismatch or industry mismatch, or empty string if none"
  }}
]"""
            try:
                async with sem:
                    data = await self.call_json(prompt, self.settings.gemini_model_extraction, max_tokens=16384)
                if isinstance(data, list):
                    return data
            except Exception:
                return []
            return []

        batches = await asyncio.gather(*(one_chunk(offset, chunk) for offset, chunk in chunks))
        all_candidates: List[Dict[str, Any]] = []
        for batch in batches:
            all_candidates.extend(batch)
        return all_candidates

    async def extract_supplier_names_from_page(
        self,
        url: str,
        content: str,
        query: str,
        plan: QueryPlan,
    ) -> List[Dict[str, Any]]:
        prompt = f"""You are harvesting a multi-vendor sourcing page. Extract every real supplier/manufacturer/company name listed on the page.

Sourcing query: "{query}"
Refined intent: "{plan.refinedQuery}"
Source URL: {url}

Rules:
- Return real supplier names only, not the directory/platform/article name.
- Include marketplaceUrl/source URL when the page is a marketplace or category listing.
- Skip tenders, jobs, definitions, generic product names, and non-companies.
- Prefer companies that plausibly make or sell the requested product.

Page text:
{content[:14000]}

Return only JSON array:
[
  {{
    "canonicalName": "Company name",
    "domain": "official-domain.com if visible else empty",
    "marketplaceUrl": "{url}",
    "country": "country if evident",
    "location": "city/state if evident",
    "description": "short evidence-based note",
    "productFit": "why this supplier fits",
    "confidence": 65
  }}
]"""
        try:
            data = await self.call_json(prompt, self.settings.gemini_model_extraction, max_tokens=12288)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    async def propose_next_queries(
        self,
        query: str,
        plan: QueryPlan,
        discovered_suppliers: List[Dict[str, Any]],
        previous_queries: List[str],
        round_index: int,
    ) -> List[str]:
        supplier_brief = [
            {
                "name": s.get("canonicalName"),
                "domain": s.get("domain"),
                "description": s.get("description"),
                "country": s.get("country"),
            }
            for s in discovered_suppliers[:40]
        ]
        prompt = f"""You are controlling an iterative supplier-discovery search.

Original query: "{query}"
Refined intent: "{plan.refinedQuery}"
Target market: "{plan.targetMarket or ''}"
Product terms: {json.dumps(plan.productTerms + plan.productSynonyms, ensure_ascii=False)}
Known OEMs: {json.dumps(plan.knownOems, ensure_ascii=False)}
Round number just completed: {round_index}

Already used queries:
{json.dumps(previous_queries[-80:], ensure_ascii=False)}

Suppliers found so far:
{json.dumps(supplier_brief, ensure_ascii=False)}

Generate the next round of 8-14 Google-style queries to improve coverage.
Use strategies such as:
- competitors/alternatives to strong discovered suppliers
- supplier category/list pages on relevant marketplaces/directories
- regional and export phrasing
- certification/capacity/industry phrases from the discovered set

Avoid repeating used queries, tenders, jobs, news, and generic definitions.
Return only JSON: {{"queries":["query 1","query 2"]}}"""
        try:
            data = await self.call_json(prompt, self.settings.gemini_model_query, max_tokens=4096, temperature=0.2)
            queries = data.get("queries", []) if isinstance(data, dict) else data
            if isinstance(queries, list):
                return [str(q).strip() for q in queries if str(q).strip()][:14]
        except Exception:
            return []
        return []

    async def rerank_search_results(
        self,
        query: str,
        plan: QueryPlan,
        results: List[Dict[str, Any]],
    ) -> Dict[str, float]:
        if not results:
            return {}
        compact = [
            {
                "url": r.get("url"),
                "title": r.get("title"),
                "snippet": r.get("snippet"),
                "domain": r.get("domain"),
            }
            for r in results[:80]
        ]
        prompt = f"""Rerank these search results for B2B supplier discovery.

Original query: "{query}"
Refined intent: "{plan.refinedQuery}"
Product terms: {json.dumps(plan.productTerms + plan.productSynonyms, ensure_ascii=False)}

Score each result from 0-100 for whether it helps identify real suppliers of the requested product.
Reward official manufacturer pages and multi-vendor category pages. Penalize jobs, tenders, definitions, unrelated products, and pure articles.

Results:
{json.dumps(compact, ensure_ascii=False)}

Return only JSON array:
[{{"url":"same URL","score":82,"reason":"short reason"}}]"""
        try:
            data = await self.call_json(prompt, self.settings.gemini_model_reasoning, max_tokens=8192)
            if not isinstance(data, list):
                return {}
            return {
                str(item.get("url")): max(0.0, min(100.0, float(item.get("score", 0))))
                for item in data
                if item.get("url")
            }
        except Exception:
            return {}

    async def extract_claims(self, vendor: str, content: str, url: str, query: str) -> List[Dict[str, Any]]:
        prompt = f"""Extract ALL verifiable supplier facts from this scraped page for procurement evaluation.

Vendor: "{vendor}"
Sourcing query: "{query}"
URL: {url}
Content:
{content[:8000]}

Extract comprehensive data including:
- Company info: country, city, address, founded_year, employees, annual_revenue
- Products: ALL product names, specifications, capacities, models
- Manufacturing: capacity, machinery, factory_size, production_capacity
- Quality: certifications (ISO, CE, BIS, etc.), quality_standards
- Business: min_order, lead_time, export_countries, clients, past_projects
- Contact: contact_email, contact_phone, website
- Reviews/ratings: any customer feedback or ratings mentioned

Return only JSON array with one object per fact:
[{{"field": "field_name", "value": "value", "confidence": "high|medium|low"}}]

Use these field names: country, city, address, certifications, founded_year, employees, annual_revenue, 
product_name, product_specs, product_capacity, product_models, min_order, lead_time, contact_email, 
contact_phone, clients, past_projects, export_countries, production_capacity, machinery, description, 
reviews, quality_standards, factory_size, certifying_body"""
        try:
            data = await self.call_json(prompt, self.settings.gemini_model_extraction, max_tokens=8192)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    async def validate_supplier_relevance(
        self,
        suppliers: List[Dict[str, Any]],
        query: str,
        capacity_spec: Optional[str],
        industry: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Post-process supplier list: score and filter by relevance to query + capacity."""
        if not suppliers:
            return suppliers

        prompt = f"""You are a procurement expert. Review these supplier candidates and score their relevance.

Sourcing query: "{query}"
Required capacity: "{capacity_spec or 'not specified'}"
Industry context: "{industry or 'industrial/manufacturing'}"

For each supplier, assign:
- relevanceScore: 0-100 (how relevant to the exact query + capacity)
- capacityMatch: true/false (if capacity spec given, does supplier match it?)
- isIrrelevant: true if supplier clearly doesn't sell this product or is a tender site
- reason: brief reason for score

Suppliers:
{json.dumps([{{"id": s.get("id"), "name": s.get("canonicalName"), "description": s.get("description"), "productFit": s.get("productFit")}} for s in suppliers[:50]], ensure_ascii=False)}

Return JSON array:
[{{"id": "vendor_id", "relevanceScore": 75, "capacityMatch": true, "isIrrelevant": false, "reason": "brief reason"}}]"""
        try:
            data = await self.call_json(prompt, self.settings.gemini_model_reasoning, max_tokens=8192)
            if not isinstance(data, list):
                return suppliers
            score_map = {item["id"]: item for item in data if item.get("id")}
            filtered = []
            for s in suppliers:
                info = score_map.get(s.get("id", ""), {})
                if info.get("isIrrelevant"):
                    continue
                s["relevanceScore"] = info.get("relevanceScore", s.get("confidence", 50))
                s["capacityMatch"] = info.get("capacityMatch", True)
                filtered.append(s)
            return filtered
        except Exception:
            return suppliers

    async def summarize_vendor(self, profile: Dict[str, Any], query: str) -> str:
        """
        Issue 3 Fix: Two-step structured extraction.
        Step 1: Free-form reading of all scraped pages.
        Step 2: Schema-constrained population of VendorSpec fields.
        Returns JSON string that frontend renders as structured spec card.
        """
        compact = compact_profile(profile)

        # Step 1: Free-form evidence digest
        evidence_text = "\n\n".join([
            f"[{p.get('pageType', 'page').upper()}] {p.get('url', '')}\n{str(p.get('content', ''))[:2000]}"
            for p in (profile.get("scrapedPages") or [])[:6]
        ])

        prompt = f"""You are a procurement research analyst. A buyer is sourcing: "{query}"

Vendor name: {profile.get('canonicalName', 'Unknown')}
Domain: {profile.get('domain', '')}

=== SCRAPED EVIDENCE ===
{evidence_text[:12000] if evidence_text else 'No scraped pages available.'}

=== EXTRACTED CLAIMS ===
{json.dumps(compact.get('claims', [])[:40], ensure_ascii=False)}

=== CERTIFICATIONS ===
{json.dumps(compact.get('certifications', []), ensure_ascii=False)}

=== CONTACT INFO ===
{json.dumps(compact.get('contactInfo', {}), ensure_ascii=False)}

TASK: Extract a complete structured vendor specification profile. Be precise and evidence-based.
For each field:
- Fill it ONLY if you found clear evidence in the scraped pages or claims
- Use "Not found" for fields with no evidence (do NOT fabricate)
- Quote capacity ranges EXACTLY as stated in the evidence

Return ONLY a JSON object matching this schema exactly:
{{
  "spec": {{
    "companyName": "exact company name",
    "companyType": "Public Ltd | Private Ltd | Partnership | MNC | etc",
    "foundedYear": "year or null",
    "yearsInBusiness": "N years or null",
    "headOffice": "city, country or null",
    "manufacturingLocations": ["location1", "location2"],
    "employeeCount": "range or number or null",
    "annualRevenue": "value or null",
    "marketFocus": ["industry1", "industry2"],

    "productName": "exact product type they manufacture",
    "productModels": ["model1", "model2"],
    "productDescription": "2-3 sentence description",
    "capacityRange": "e.g. 10 TPH to 500 TPH or null",
    "maxLiftHeight": "e.g. up to 60m or null",
    "maxConveyingLength": "e.g. up to 200m or null",

    "driveType": "e.g. Electric Motor with Gearbox or null",
    "powerRange": "e.g. 7.5 kW to 75 kW or null",
    "beltChainSpeed": "e.g. 0.5 to 2.5 m/s or null",
    "bucketSize": "e.g. 200mm x 150mm or null",
    "bucketMaterial": "e.g. HDPE / MS / SS or null",
    "casing": "e.g. MS / SS or null",
    "inclination": "e.g. 60-90 degrees or null",
    "temperatureRange": "e.g. -20°C to 250°C or null",
    "customizable": "Yes / No / On request or null",

    "certifications": ["cert1", "cert2"],
    "qualityStandards": ["std1", "std2"],
    "safetyFeatures": ["feature1", "feature2"],

    "clientsServed": ["client1", "client2"],
    "exportCountries": ["country1", "country2"],
    "minOrderQty": "e.g. 1 unit or null",
    "leadTime": "e.g. 4-6 weeks or null",
    "warrantyPeriod": "e.g. 12 months or null",

    "contactEmail": "email or null",
    "contactPhone": "phone or null",
    "website": "url or null",

    "dataQuality": "High | Medium | Low - brief reason",
    "missingFields": ["field1 not found", "field2 not found"],
    "sourcesUsed": ["url1", "url2"]
  }},
  "summary": "3-4 sentence executive summary for a procurement manager: what this vendor does, why they are or aren't a good fit for the query, their key strengths, and any risks or data gaps."
}}"""
        try:
            data = await self.call_json(prompt, self.settings.gemini_model_reasoning, max_tokens=8192)
            if isinstance(data, dict):
                return json.dumps(data)
            return json.dumps({"spec": {}, "summary": str(data) if data else ""})
        except Exception as e:
            # Fallback to plain text summary
            return json.dumps({"spec": {}, "summary": fallback_text_summary(profile, query)})

    async def answer_question(self, profile: Dict[str, Any], query: str, question: str) -> str:
        prompt = f"""Answer using only this cached vendor profile. If the data is missing, say what is missing.

Sourcing query: "{query}"
Question: "{question}"
Vendor profile:
{json.dumps(compact_profile(profile), ensure_ascii=False)}

Return only JSON: {{"answer":"concise answer"}}"""
        data = await self.call_json(prompt, self.settings.gemini_model_reasoning, max_tokens=4096)
        return str(data.get("answer") or "")

    async def rank(self, profiles: List[Dict[str, Any]], query: str, objective: str, top_n: int) -> List[Dict[str, Any]]:
        prompt = f"""Rank these vendors for a procurement shortlist.

Sourcing query: "{query}"
Objective: "{objective}"
Top N requested: {top_n}

Vendors:
{json.dumps([compact_profile(p) for p in profiles], ensure_ascii=False)}

Return only JSON array:
[{{"vendorId":"id","rank":1,"score":88,"reason":"specific reason","risks":["risk"],"topFor":"best use case"}}]"""
        data = await self.call_json(prompt, self.settings.gemini_model_reasoning, max_tokens=12288)
        return data if isinstance(data, list) else []


def parse_json(text: str) -> Any:
    clean = text.strip()
    clean = re.sub(r"^```(?:json)?\s*", "", clean, flags=re.I)
    clean = re.sub(r"\s*```$", "", clean)
    try:
        return json.loads(clean)
    except Exception:
        match = re.search(r"(\[[\s\S]*\]|\{[\s\S]*\})", clean)
        if not match:
            raise
        return json.loads(match.group(1))


def fallback_queries(query: str) -> List[str]:
    terms = query.strip()
    return dedupe([
        f"{terms} manufacturer", f"{terms} supplier", f"{terms} exporter", f"{terms} OEM",
        f"{terms} official website", f"{terms} company", f"{terms} systems integrator",
        f"{terms} suppliers list", f"best {terms} manufacturers",
        f"{terms} site:indiamart.com", f"{terms} site:tradeindia.com", f"{terms} site:alibaba.com",
        f"{terms} site:thomasnet.com", f"{terms} ISO certified", f"{terms} factory",
    ])


def compact_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    scraped_pages = profile.get("scrapedPages", [])
    return {
        "id": profile.get("id"),
        "canonicalName": profile.get("canonicalName"),
        "domain": profile.get("domain"),
        "country": profile.get("country"),
        "location": profile.get("location"),
        "description": profile.get("description"),
        "productFit": profile.get("productFit"),
        "certifications": profile.get("certifications", [])[:20],
        "claims": profile.get("claims", [])[:60],
        "reviews": profile.get("reviews", [])[:10],
        "contactInfo": profile.get("contactInfo", {}),
        "employeeCount": profile.get("employeeCount"),
        "annualRevenue": profile.get("annualRevenue"),
        "foundedYear": profile.get("foundedYear"),
        "sourcesCount": len(profile.get("sources", [])),
        "scrapedPagesCount": len(profile.get("scrapedPages", [])),
        "trustScore": profile.get("trustScore"),
        "scoreBreakdown": profile.get("scoreBreakdown", {}),
        "allProducts": profile.get("allProducts", [])[:20],
        "sourceUrls": [
            {"url": s.get("url"), "label": s.get("label"), "tier": s.get("tier")}
            for s in profile.get("sources", [])[:20]
        ],
        "evidenceSnippets": [
            {
                "url": page.get("url"),
                "pageType": page.get("pageType"),
                "content": str(page.get("content") or "")[:1200],
            }
            for page in scraped_pages[:8]
        ],
    }


def fallback_text_summary(profile: Dict[str, Any], query: str) -> str:
    """Generate a plain-text fallback summary when AI call fails."""
    lines = [
        f"{profile.get('canonicalName', 'Unknown vendor')} ({profile.get('domain', 'domain unknown')})",
        profile.get("description") or "",
        f"Product fit: {profile.get('productFit')}" if profile.get("productFit") else "",
        f"Location: {profile.get('location') or profile.get('country')}" if profile.get("location") or profile.get("country") else "",
        f"Certifications: {', '.join(profile.get('certifications', []))}" if profile.get("certifications") else "",
        f"Research: {len(profile.get('scrapedPages', []))} pages scraped, {len(profile.get('sources', []))} sources, {len(profile.get('claims', []))} extracted facts.",
    ]
    return " | ".join(line for line in lines if line)


def clean_candidate(raw: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    name = str(raw.get("canonicalName") or "").strip()
    if len(name) < 2:
        return None
    confidence = re.search(r"\d+", str(raw.get("confidence") or "55"))
    source_indexes = []
    for item in raw.get("sourceIndexes", []):
        try:
            source_indexes.append(int(item))
        except Exception:
            continue
    return {
        "canonicalName": name[:120],
        "domain": str(raw.get("domain") or "").lower().removeprefix("www.").strip(),
        "marketplaceUrl": str(raw.get("marketplaceUrl") or "").strip(),
        "country": str(raw.get("country") or "").strip() or None,
        "location": str(raw.get("location") or "").strip() or None,
        "description": str(raw.get("description") or "").strip()[:500] or None,
        "productFit": str(raw.get("productFit") or "").strip()[:500] or None,
        "confidence": clamp_int(int(confidence.group(0)) if confidence else 55, 0, 100),
        "sourceIndexes": source_indexes,
        "relevanceIssue": str(raw.get("relevanceIssue") or "").strip()[:300] or None,
    }
