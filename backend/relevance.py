"""
Advanced Search Relevance Engine for VendorHub
================================================

This module implements a 4-pillar smart search algorithm:

1. INTENT EXTRACTION   - Deep structured decomposition of user queries into
                         product, capacity, industry, geography, and constraint
                         dimensions.  Works both via LLM (rich) and via a
                         deterministic NLP-style fallback (fast / no API cost).

2. STRUCTURED FILTERING - Multi-layer pre- and post-filter that removes search
                          results that are structurally irrelevant (wrong domain
                          type, wrong capacity band, wrong industry sector).

3. WEIGHTED RANKING     - Every surviving search result receives a composite
                          relevance score built from query-position signal,
                          domain-authority signal, keyword-density signal,
                          capacity-proximity signal, and industry-match signal.

4. SEMANTIC MATCHING    - TF-IDF-style token overlap scoring plus n-gram
                          matching against the extracted intent dimensions.
                          Operates purely in Python (no external model needed).

The pipeline:

    raw_query
        |
        v
    [Intent Extraction]  -->  StructuredIntent
        |
        v
    [Search via Serper]  -->  List[SearchResult]
        |
        v
    [Structured Filter]  -->  fewer SearchResult (junk removed)
        |
        v
    [Semantic Match + Weighted Rank]  -->  scored & sorted SearchResult[]
        |
        v
    [LLM name extraction on TOP results only]
        |
        v
    [Post-extraction relevance gate]  -->  final SupplierCandidate[]
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# 1. INTENT EXTRACTION  (deterministic NLP-style fallback)
# ---------------------------------------------------------------------------

# Capacity patterns: "150 tph", "100 ton/hr", "500 kg/h", "200 m3/h", etc.
_CAPACITY_RE = re.compile(
    r"(\d[\d,.]*)\s*"
    r"(tph|t/h|ton/?hr?|tons?\s*/\s*h(?:ou)?r?|"
    r"mtph|mt/h|"
    r"kg/?h|kgs?\s*/\s*h(?:ou)?r?|"
    r"m3/?h|m\u00b3/h|"
    r"lph|l/h|litre?s?\s*/\s*h(?:ou)?r?|"
    r"bph|bags?\s*/\s*h(?:ou)?r?|"
    r"hp|kw|mw|"
    r"mm|cm|m|meter|metre|inch|ft|feet|"
    r"liter|litre|gallon|"
    r"rpm|"
    r"tpd|t/d|tons?\s*/\s*day|"
    r"ton|tons|mt|metric\s*ton)"
    r"(?:\b|$)",
    re.I,
)

# Industry keyword families
_INDUSTRY_FAMILIES: Dict[str, List[str]] = {
    "mineral": ["mining", "mineral processing", "mineral", "ore", "quarry",
                 "aggregate", "cement", "calcium carbonate", "calcium", "ite",
                 "ite processing", "metallurgy", "metallurgical", "beneficiation",
                 "crushing", "grinding", "screening", "coal", "limestone",
                 "granite", "basalt", "silica"],
    "metal": ["metal", "steel", "iron", "aluminum", "aluminium", "copper", "zinc",
              "foundry", "smelting", "forging", "casting", "rolling mill",
              "metal fabrication", "stainless steel", "alloy", "metallurgy"],
    "chemical": ["chemical", "petrochemical", "pharmaceutical", "pharma",
                 "fertilizer", "polymer", "resin", "plastic", "rubber",
                 "coating", "paint", "adhesive", "detergent", "solvent"],
    "food": ["food", "grain", "flour", "rice", "sugar", "dairy", "beverage",
             "spice", "edible", "bakery", "cereal", "snack", "confectionery"],
    "agro": ["agriculture", "agro", "farming", "seed", "fertiliser",
             "organic farming", "crop", "harvest", "poultry", "feed",
             "animal feed", "cattle feed"],
    "power": ["power plant", "thermal power", "solar", "wind energy",
              "hydroelectric", "biomass", "energy", "turbine", "boiler",
              "generator"],
    "construction": ["construction", "building", "civil", "concrete",
                     "prefab", "scaffolding", "structural", "infrastructure",
                     "road", "bridge"],
    "packaging": ["packaging", "corrugated", "carton", "box", "label",
                  "shrink wrap", "blister pack", "pouch"],
    "textile": ["textile", "fabric", "yarn", "garment", "weaving",
                "spinning", "dyeing", "knitting"],
    "water": ["water treatment", "wastewater", "effluent", "desalination",
              "filtration", "reverse osmosis", "sewage"],
}

# Product-type signals for heavy/industrial equipment
_INDUSTRIAL_EQUIPMENT_KEYWORDS = {
    "bucket elevator", "belt conveyor", "screw conveyor", "vibrating screen",
    "jaw crusher", "cone crusher", "impact crusher", "ball mill", "rod mill",
    "sag mill", "rotary kiln", "rotary dryer", "cyclone", "hydrocyclone",
    "thickener", "filter press", "centrifuge", "magnetic separator",
    "flotation cell", "apron feeder", "pan feeder", "grizzly feeder",
    "hopper", "silo", "dust collector", "bag filter", "electrostatic precipitator",
    "pneumatic conveyor", "chain conveyor", "drag chain conveyor",
    "mixer", "blender", "reactor", "heat exchanger", "boiler", "compressor",
    "pump", "valve", "crane", "hoist", "winch",
}


@dataclass
class StructuredIntent:
    """Fully decomposed user intent from the original query."""
    original_query: str
    product_terms: List[str] = field(default_factory=list)        # core product names
    product_synonyms: List[str] = field(default_factory=list)     # alternate product names
    capacity_value: Optional[float] = None                        # numeric capacity
    capacity_unit: Optional[str] = None                           # e.g. "tph"
    capacity_raw: Optional[str] = None                            # e.g. "150 tph"
    capacity_min: Optional[float] = None                          # minimum acceptable
    capacity_max: Optional[float] = None                          # maximum acceptable
    industry_primary: Optional[str] = None                        # user-stated industry
    industry_family: List[str] = field(default_factory=list)      # expanded related industries
    exclude_industries: List[str] = field(default_factory=list)   # industries to exclude
    country: Optional[str] = None
    region: Optional[str] = None
    is_heavy_equipment: bool = False                              # industrial vs. light
    must_have_keywords: List[str] = field(default_factory=list)   # ALL of these must appear
    nice_to_have_keywords: List[str] = field(default_factory=list)
    negative_keywords: List[str] = field(default_factory=list)    # these disqualify


def extract_intent_deterministic(query: str, country: Optional[str] = None,
                                  industry: Optional[str] = None) -> StructuredIntent:
    """
    Pure-Python intent extractor.  No LLM call.  Fast and deterministic.
    Used as the baseline; LLM output enriches it.
    """
    q_lower = query.lower().strip()

    # --- Capacity ---
    cap_match = _CAPACITY_RE.search(q_lower)
    cap_value = None
    cap_unit = None
    cap_raw = None
    if cap_match:
        try:
            cap_value = float(cap_match.group(1).replace(",", ""))
        except ValueError:
            cap_value = None
        cap_unit = cap_match.group(2).strip().lower()
        cap_raw = cap_match.group(0).strip()

    # Capacity tolerance band (allow +/-40% for sensible range)
    cap_min = cap_value * 0.4 if cap_value else None
    cap_max = cap_value * 3.0 if cap_value else None

    # --- Industry detection ---
    industry_primary = (industry or "").strip().lower() or None
    if not industry_primary:
        # First: check if the family name itself appears as a word in the query
        for family_name in _INDUSTRY_FAMILIES:
            if re.search(rf"\b{re.escape(family_name)}\b", q_lower):
                industry_primary = family_name
                break
        # Second: check keywords within each family (word-boundary aware)
        if not industry_primary:
            best_family = None
            best_hits = 0
            for family_name, keywords in _INDUSTRY_FAMILIES.items():
                hits = 0
                for kw in keywords:
                    if len(kw) <= 3:
                        # Short keywords: exact word boundary match
                        if re.search(rf"\b{re.escape(kw)}\b", q_lower):
                            hits += 1
                    else:
                        if kw in q_lower:
                            hits += 1
                if hits > best_hits:
                    best_hits = hits
                    best_family = family_name
            if best_family and best_hits > 0:
                industry_primary = best_family

    industry_family: List[str] = []
    exclude_industries: List[str] = []
    if industry_primary and industry_primary in _INDUSTRY_FAMILIES:
        industry_family = list(_INDUSTRY_FAMILIES[industry_primary])
        # Auto-exclude contradictory industries for heavy equipment
        if industry_primary in ("mineral", "metal", "chemical", "power", "construction"):
            exclude_industries = list(_INDUSTRY_FAMILIES.get("agro", [])) + list(_INDUSTRY_FAMILIES.get("food", []))
        elif industry_primary in ("food", "agro"):
            exclude_industries = list(_INDUSTRY_FAMILIES.get("mineral", [])) + list(_INDUSTRY_FAMILIES.get("metal", []))

    # --- Product terms ---
    # Remove capacity spec and industry from query to isolate product terms
    product_q = q_lower
    if cap_raw:
        product_q = product_q.replace(cap_raw, " ")
    if industry_primary:
        product_q = product_q.replace(industry_primary, " ")
    # Remove common filler words
    for filler in ["for", "in", "the", "a", "an", "with", "and", "or", "of", "to",
                   "find", "search", "show", "me", "best", "top", "suppliers",
                   "manufacturers", "vendors", "exporters", "india", "china", "usa",
                   "manufacturer", "supplier", "vendor", "exporter"]:
        product_q = re.sub(rf"\b{re.escape(filler)}\b", " ", product_q)
    product_terms = [t.strip() for t in product_q.split() if len(t.strip()) > 2]

    # Also look for multi-word product names
    product_phrases: List[str] = []
    for equipment in _INDUSTRIAL_EQUIPMENT_KEYWORDS:
        if equipment in q_lower:
            product_phrases.append(equipment)

    # --- Heavy equipment detection ---
    is_heavy = any(eq in q_lower for eq in _INDUSTRIAL_EQUIPMENT_KEYWORDS)
    if cap_value and cap_unit in ("tph", "t/h", "ton/hr", "mtph", "mt/h", "tpd", "t/d"):
        is_heavy = True

    # --- Build must-have keywords ---
    must_have: List[str] = []
    if product_phrases:
        must_have.extend(product_phrases)
    elif product_terms:
        # The longest meaningful product term is "must have"
        must_have.append(max(product_terms, key=len) if product_terms else "")

    nice_to_have: List[str] = product_terms.copy()
    if cap_raw:
        nice_to_have.append(cap_raw)

    # --- Negative keywords for heavy equipment ---
    negative: List[str] = []
    if is_heavy and industry_primary in ("mineral", "metal", "chemical", "power", "construction"):
        negative.extend(["agriculture", "agro", "farming", "seed", "organic farming",
                        "poultry", "cattle feed", "animal feed"])
    if is_heavy:
        negative.extend(["tender", "tenders", "bid", "procurement notice",
                        "recruitment", "job opening", "career"])

    return StructuredIntent(
        original_query=query,
        product_terms=product_terms,
        product_synonyms=product_phrases,
        capacity_value=cap_value,
        capacity_unit=cap_unit,
        capacity_raw=cap_raw,
        capacity_min=cap_min,
        capacity_max=cap_max,
        industry_primary=industry_primary,
        industry_family=industry_family,
        exclude_industries=exclude_industries,
        country=country,
        is_heavy_equipment=is_heavy,
        must_have_keywords=must_have,
        nice_to_have_keywords=nice_to_have,
        negative_keywords=negative,
    )


def merge_llm_intent(base: StructuredIntent, llm_plan: Dict[str, Any]) -> StructuredIntent:
    """Merge LLM query-plan output into the deterministic intent."""
    # LLM may provide better product terms
    llm_product_terms = [str(x) for x in llm_plan.get("productTerms", []) if x]
    if llm_product_terms:
        combined = list(dict.fromkeys(base.product_terms + llm_product_terms))
        base.product_terms = combined[:15]

    # LLM may detect more synonyms
    llm_synonyms = [str(x) for x in llm_plan.get("productSynonyms", []) if x]
    if llm_synonyms:
        base.product_synonyms = list(dict.fromkeys(base.product_synonyms + llm_synonyms))[:10]

    # LLM-provided capacity spec can override if ours missed
    llm_cap = str(llm_plan.get("capacitySpec") or "").strip()
    if llm_cap and not base.capacity_value:
        cap_match = _CAPACITY_RE.search(llm_cap.lower())
        if cap_match:
            try:
                base.capacity_value = float(cap_match.group(1).replace(",", ""))
                base.capacity_unit = cap_match.group(2).strip().lower()
                base.capacity_raw = cap_match.group(0).strip()
                base.capacity_min = base.capacity_value * 0.4
                base.capacity_max = base.capacity_value * 3.0
            except ValueError:
                pass

    # LLM industry expansion
    llm_industries = [str(x) for x in llm_plan.get("industryExpansion", []) if x]
    if llm_industries:
        base.industry_family = list(dict.fromkeys(base.industry_family + llm_industries))[:20]

    # LLM exclude industries
    llm_exclude = [str(x) for x in llm_plan.get("excludeIndustries", []) if x]
    if llm_exclude:
        base.exclude_industries = list(dict.fromkeys(base.exclude_industries + llm_exclude))[:15]

    return base


# ---------------------------------------------------------------------------
# 2. STRUCTURED FILTERING
# ---------------------------------------------------------------------------

# Domains that are always irrelevant for vendor discovery
HARD_BLOCK_DOMAINS: Set[str] = {
    "classictenders.com", "tendersinfo.com", "tenderspark.com", "tendersniper.com",
    "eprocure.gov.in", "gem.gov.in", "merx.com", "tenderspage.com", "biddetail.com",
    "govtenders.in", "ted.europa.eu", "boq.co.in", "globaltenders.com",
    "tenderbulletin.com", "infozest.in", "tenderdetail.com", "bidplus.in",
    "e-bidding.net", "e-tender.biz",
    # News/blog/social
    "medium.com", "quora.com", "reddit.com", "businessinsider.com",
    "economictimes.com", "financialexpress.com", "livemint.com",
    "moneycontrol.com", "naukri.com", "indeed.com", "shine.com",
    "timesjobs.com", "glassdoor.com", "glassdoor.co.in",
    # General reference
    "wikipedia.org", "wikimedia.org", "wiktionary.org",
    "pinterest.com", "twitter.com", "x.com", "tiktok.com",
    "facebook.com", "instagram.com", "youtube.com",
    "loc.gov", "metoree.com", "cemanet.org",
    # PDF aggregators
    "scribd.com", "slideshare.net", "academia.edu", "researchgate.net",
    # Marketplaces / directories that should only contribute extracted sellers
    "accio.com", "bossgoo.com", "dial4trade.com", "ebay.com",
    "iqsdirectory.com", "tradewheel.com",
}

TENDER_URL_PATTERNS = re.compile(
    r"(?:tender|bid|procurement|rfq|rfp|auction|e-?proc|eprocure|notice)",
    re.I,
)

JOB_URL_PATTERNS = re.compile(
    r"(?:career|job|recruit|hiring|vacancy|openings|naukri|indeed)",
    re.I,
)


def _domain_clean(domain: str) -> str:
    return (domain or "").lower().removeprefix("www.").strip()


def is_hard_blocked(domain: str) -> bool:
    clean = _domain_clean(domain)
    return any(clean == d or clean.endswith("." + d) for d in HARD_BLOCK_DOMAINS)


def is_tender_url(url: str, domain: str) -> bool:
    if "tender" in _domain_clean(domain):
        return True
    return bool(TENDER_URL_PATTERNS.search(url))


def is_job_url(url: str, domain: str) -> bool:
    clean = _domain_clean(domain)
    if any(jd in clean for jd in ("naukri", "indeed", "shine", "timesjobs", "glassdoor")):
        return True
    return bool(JOB_URL_PATTERNS.search(url))


def _extract_capacity_from_text(text: str) -> List[Tuple[float, str]]:
    """Extract all capacity mentions from a snippet/title."""
    capacities: List[Tuple[float, str]] = []
    for m in _CAPACITY_RE.finditer(text.lower()):
        try:
            val = float(m.group(1).replace(",", ""))
            unit = m.group(2).strip().lower()
            capacities.append((val, unit))
        except ValueError:
            continue
    return capacities


def _units_compatible(unit_a: str, unit_b: str) -> bool:
    """Check if two capacity units are measuring the same dimension."""
    throughput = {"tph", "t/h", "ton/hr", "tons/hr", "tons/hour", "mtph", "mt/h",
                  "ton", "tons", "mt", "metric ton"}
    mass_rate_kg = {"kg/h", "kgs/h", "kgs/hour", "kg/hr"}
    volume_rate = {"m3/h", "m\u00b3/h", "lph", "l/h", "litres/h", "liters/h",
                   "gallon"}
    daily = {"tpd", "t/d", "tons/day"}
    power = {"hp", "kw", "mw"}
    length = {"mm", "cm", "m", "meter", "metre", "inch", "ft", "feet"}
    speed = {"rpm"}

    groups = [throughput, mass_rate_kg, volume_rate, daily, power, length, speed]
    for g in groups:
        if unit_a in g and unit_b in g:
            return True
    return unit_a == unit_b


def structural_filter(
    results: List[Dict[str, Any]],
    intent: StructuredIntent,
) -> List[Dict[str, Any]]:
    """
    Layer 1: Hard domain/URL blocks.
    Layer 2: Capacity band filter (if capacity specified).
    Layer 3: Industry mismatch filter.
    Layer 4: Negative keyword filter.

    Each result gets an `_filter_flags` dict attached indicating why it was
    kept or what penalty to apply later.
    """
    kept: List[Dict[str, Any]] = []

    for r in results:
        domain = str(r.get("domain", ""))
        url = str(r.get("url", ""))
        title = str(r.get("title", ""))
        snippet = str(r.get("snippet", ""))
        text = f"{title} {snippet}".lower()

        # --- Layer 1: Hard domain block ---
        if is_hard_blocked(domain):
            continue
        if is_tender_url(url, domain):
            continue
        if is_job_url(url, domain):
            continue

        flags: Dict[str, Any] = {
            "capacity_penalty": 0.0,
            "industry_penalty": 0.0,
            "negative_penalty": 0.0,
        }

        # --- Layer 2: Capacity band filter ---
        if intent.capacity_value and intent.capacity_unit:
            mentioned_caps = _extract_capacity_from_text(text)
            if mentioned_caps:
                # Check if ANY mentioned capacity is within the acceptable band
                has_compatible = False
                has_too_small = False
                for val, unit in mentioned_caps:
                    if _units_compatible(unit, intent.capacity_unit):
                        if intent.capacity_min and val < intent.capacity_min:
                            has_too_small = True
                        elif intent.capacity_max and val > intent.capacity_max:
                            pass  # Too large is less of a problem - they might offer smaller too
                        else:
                            has_compatible = True

                if has_too_small and not has_compatible:
                    # Result mentions only capacities that are WAY below the user's need
                    # Don't hard-remove: some manufacturers sell multiple sizes.
                    # But apply heavy penalty.
                    flags["capacity_penalty"] = 0.6

        # --- Layer 3: Industry mismatch ---
        if intent.exclude_industries:
            exclude_hits = sum(1 for kw in intent.exclude_industries if kw.lower() in text)
            industry_hits = sum(1 for kw in intent.industry_family if kw.lower() in text)
            if exclude_hits > 0 and industry_hits == 0:
                # Text mentions excluded industry but NOT the desired one
                flags["industry_penalty"] = min(0.5, exclude_hits * 0.2)

        # --- Layer 4: Negative keyword filter ---
        if intent.negative_keywords:
            neg_hits = sum(1 for kw in intent.negative_keywords if kw.lower() in text)
            if neg_hits > 0:
                flags["negative_penalty"] = min(0.4, neg_hits * 0.15)

        # Hard-remove only if combined penalty is catastrophic
        total_penalty = (flags["capacity_penalty"] +
                        flags["industry_penalty"] +
                        flags["negative_penalty"])
        if total_penalty >= 1.0:
            continue  # Completely irrelevant

        r["_filter_flags"] = flags
        kept.append(r)

    return kept


# ---------------------------------------------------------------------------
# 3. WEIGHTED RANKING  +  4. SEMANTIC MATCHING
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> List[str]:
    """Lowercase tokenize, remove very short tokens."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1]


def _ngrams(tokens: List[str], n: int) -> List[str]:
    """Generate n-grams from token list."""
    return [" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


def _build_query_signature(intent: StructuredIntent) -> Dict[str, float]:
    """
    Build a weighted token bag from the structured intent.
    Each token gets a weight reflecting its importance.
    """
    signature: Dict[str, float] = {}

    # Product terms (highest weight)
    for term in intent.product_terms:
        for token in _tokenize(term):
            signature[token] = max(signature.get(token, 0), 3.0)

    # Product synonyms / phrases
    for phrase in intent.product_synonyms:
        for token in _tokenize(phrase):
            signature[token] = max(signature.get(token, 0), 2.5)
        # Also store the full phrase for n-gram matching
        signature[phrase.lower()] = 4.0

    # Capacity tokens (medium-high weight)
    if intent.capacity_raw:
        for token in _tokenize(intent.capacity_raw):
            signature[token] = max(signature.get(token, 0), 2.0)

    # Industry family terms (medium weight)
    for term in intent.industry_family:
        for token in _tokenize(term):
            signature[token] = max(signature.get(token, 0), 1.5)

    # Must-have keywords (high weight)
    for kw in intent.must_have_keywords:
        for token in _tokenize(kw):
            signature[token] = max(signature.get(token, 0), 3.0)

    # Nice-to-have
    for kw in intent.nice_to_have_keywords:
        for token in _tokenize(kw):
            signature[token] = max(signature.get(token, 0), 1.0)

    return signature


def _compute_semantic_score(text: str, signature: Dict[str, float],
                             intent: StructuredIntent) -> float:
    """
    TF-IDF-like semantic matching score for a piece of text against the intent.

    Components:
    - Token overlap with weighted signature
    - N-gram phrase matching (bigrams, trigrams)
    - Exact product phrase matching (bonus)
    """
    text_lower = text.lower()
    tokens = _tokenize(text_lower)
    if not tokens:
        return 0.0

    token_set = set(tokens)

    # --- Token overlap score ---
    matched_weight = 0.0
    total_weight = sum(signature.values()) or 1.0
    for token, weight in signature.items():
        if " " not in token and token in token_set:
            matched_weight += weight

    token_score = matched_weight / total_weight  # 0..1

    # --- N-gram phrase matching ---
    bigrams = set(_ngrams(tokens, 2))
    trigrams = set(_ngrams(tokens, 3))

    phrase_score = 0.0
    phrase_count = 0
    for phrase in intent.product_synonyms:
        phrase_tokens = _tokenize(phrase)
        if len(phrase_tokens) >= 3:
            phrase_str = " ".join(phrase_tokens[:3])
            if phrase_str in trigrams:
                phrase_score += 1.0
                phrase_count += 1
        if len(phrase_tokens) >= 2:
            phrase_str = " ".join(phrase_tokens[:2])
            if phrase_str in bigrams:
                phrase_score += 0.7
                phrase_count += 1

    # Also check must-have as phrases
    for phrase in intent.must_have_keywords:
        if phrase.lower() in text_lower:
            phrase_score += 1.0
            phrase_count += 1

    phrase_score = min(1.0, phrase_score / max(1, len(intent.product_synonyms) + len(intent.must_have_keywords)))

    # --- Exact capacity mention bonus ---
    cap_bonus = 0.0
    if intent.capacity_raw and intent.capacity_raw.lower() in text_lower:
        cap_bonus = 0.15

    # --- Industry mention bonus ---
    industry_bonus = 0.0
    if intent.industry_family:
        ind_hits = sum(1 for kw in intent.industry_family if kw.lower() in text_lower)
        industry_bonus = min(0.15, ind_hits * 0.05)

    # Combine
    return (token_score * 0.45) + (phrase_score * 0.30) + cap_bonus + industry_bonus


def compute_result_relevance(
    result: Dict[str, Any],
    intent: StructuredIntent,
    signature: Dict[str, float],
    result_index: int,
    total_results: int,
) -> float:
    """
    Compute a composite relevance score for a single search result.

    Components and weights:
    - Semantic match score     (40%)
    - Search position signal   (15%)  — earlier results are better
    - Domain authority signal   (15%)  — known B2B marketplaces get bonus
    - Capacity proximity       (15%)  — how close is mentioned capacity to target
    - Filter penalty reduction (15%)  — deductions from structural filter
    """
    title = str(result.get("title", ""))
    snippet = str(result.get("snippet", ""))
    domain = str(result.get("domain", ""))
    text = f"{title} {snippet}"

    # --- 1. Semantic match ---
    semantic = _compute_semantic_score(text, signature, intent)

    # --- 2. Position signal ---
    position = result.get("position", result_index + 1)
    # Decay: position 1 = 1.0, position 10 = ~0.7, position 30 = ~0.4
    position_score = 1.0 / (1.0 + 0.04 * (position - 1))

    # --- 3. Domain authority ---
    from .search import SOURCE_TIERS, is_directory_domain
    domain_clean = _domain_clean(domain)
    domain_score = 0.5  # default for unknown
    for key, info in SOURCE_TIERS.items():
        if key in domain_clean:
            domain_score = float(info.get("weight", 0.5))
            break
    # Official/non-directory sites get a bonus for being potential manufacturers
    if not is_directory_domain(domain_clean) and domain_clean:
        domain_score = max(domain_score, 0.7)

    # --- 4. Capacity proximity ---
    cap_score = 0.5  # neutral if no capacity specified
    if intent.capacity_value and intent.capacity_unit:
        mentioned_caps = _extract_capacity_from_text(text)
        if mentioned_caps:
            best_proximity = 0.0
            for val, unit in mentioned_caps:
                if _units_compatible(unit, intent.capacity_unit):
                    # Ratio-based proximity: perfect match = 1.0
                    ratio = val / intent.capacity_value if intent.capacity_value else 1.0
                    if 0.5 <= ratio <= 2.5:
                        proximity = 1.0 - abs(1.0 - ratio) * 0.5
                        best_proximity = max(best_proximity, proximity)
                    elif ratio < 0.5:
                        # Way too small
                        best_proximity = max(best_proximity, ratio * 0.4)
            cap_score = best_proximity if best_proximity > 0 else 0.3
        else:
            # No capacity mentioned — neutral (could be a manufacturer who doesn't list capacity in snippet)
            cap_score = 0.5

    # --- 5. Filter penalty ---
    flags = result.get("_filter_flags", {})
    penalty = (flags.get("capacity_penalty", 0) +
              flags.get("industry_penalty", 0) +
              flags.get("negative_penalty", 0))
    filter_score = max(0.0, 1.0 - penalty)

    # --- Composite ---
    score = (
        semantic * 0.40 +
        position_score * 0.15 +
        domain_score * 0.15 +
        cap_score * 0.15 +
        filter_score * 0.15
    )

    return round(score, 4)


def rank_results(
    results: List[Dict[str, Any]],
    intent: StructuredIntent,
) -> List[Dict[str, Any]]:
    """
    Score and sort all search results by composite relevance.
    Attaches `_relevance_score` to each result.
    """
    signature = _build_query_signature(intent)
    total = len(results)

    for i, r in enumerate(results):
        r["_relevance_score"] = compute_result_relevance(r, intent, signature, i, total)

    # Sort descending by relevance
    results.sort(key=lambda x: x.get("_relevance_score", 0), reverse=True)
    return results


# ---------------------------------------------------------------------------
# POST-EXTRACTION RELEVANCE GATE
# ---------------------------------------------------------------------------

def score_candidate_relevance(
    candidate: Dict[str, Any],
    intent: StructuredIntent,
) -> Dict[str, Any]:
    """
    After LLM extracts supplier names, apply a deterministic relevance score.
    This catches cases where the LLM included irrelevant suppliers.

    Returns the candidate with added `_smart_score` and `_smart_flags`.
    """
    name = str(candidate.get("canonicalName", "")).lower()
    desc = str(candidate.get("description", "")).lower()
    product_fit = str(candidate.get("productFit", "")).lower()
    text = f"{name} {desc} {product_fit}"

    flags: List[str] = []
    score = 50  # base

    # --- Product relevance ---
    # Also check sources' query strings for product hits (a vendor found via a
    # "bucket elevator" search query should not be penalised for having a sparse
    # description that was extracted without full context).
    source_query_texts = " ".join(
        str(src.get("sourceQuery") or "")
        for src in (candidate.get("sources") or [])
    ).lower()
    extended_text = f"{text} {source_query_texts}"

    product_hits = 0
    for term in intent.product_synonyms + intent.must_have_keywords:
        if term.lower() in extended_text:
            product_hits += 1
    for term in intent.product_terms:
        if term.lower() in extended_text:
            product_hits += 1

    if product_hits >= 2:
        score += 25
    elif product_hits == 1:
        score += 15
    else:
        # No product keyword match at all — strong signal of irrelevance
        # BUT reduce the penalty if the candidate has a real domain (official website)
        # since description may just be short
        has_domain = bool(str(candidate.get("domain") or "").strip())
        score -= 20 if has_domain else 30
        flags.append("no_product_match")

    # --- Capacity check ---
    if intent.capacity_value and intent.capacity_unit:
        mentioned = _extract_capacity_from_text(text)
        cap_ok = False
        cap_too_small = False
        for val, unit in mentioned:
            if _units_compatible(unit, intent.capacity_unit):
                if intent.capacity_min and val < intent.capacity_min:
                    cap_too_small = True
                else:
                    cap_ok = True
        if cap_ok:
            score += 15
        elif cap_too_small:
            score -= 25
            flags.append("capacity_too_small")
        # If no capacity mentioned in description, that's neutral (manufacturer may still be valid)

    # --- Industry check ---
    # Issue 1 Fix: Use a more precise classifier with explicit exclusion rules
    # Check ALL text including source queries for better classification
    if intent.exclude_industries:
        excl_hits = sum(1 for kw in intent.exclude_industries if kw.lower() in extended_text)
        ind_hits = sum(1 for kw in intent.industry_family if kw.lower() in extended_text)
        if excl_hits > 0 and ind_hits == 0:
            # Strong signal of wrong industry — heavier penalty (makes wrong_industry + score < 30 = hard drop)
            score -= 35  # Increased from 25 to ensure hard drop in gate_candidates
            flags.append("wrong_industry")
        elif excl_hits > 0 and ind_hits > 0:
            # Mixed signals — mild penalty; candidate goes to Borderline bucket
            score -= 10
            flags.append("mixed_industry")

    if intent.industry_family:
        ind_hits = sum(1 for kw in intent.industry_family if kw.lower() in text)
        if ind_hits > 0:
            score += 10

    # --- Negative keywords ---
    if intent.negative_keywords:
        neg_hits = sum(1 for kw in intent.negative_keywords if kw.lower() in text)
        if neg_hits > 0:
            score -= neg_hits * 10
            flags.append("negative_keyword_hit")

    # --- Name quality check ---
    # Very generic or too-short names
    if len(name) < 4:
        score -= 15
        flags.append("name_too_short")

    # Confidence from LLM
    llm_confidence = candidate.get("confidence", 50)
    if isinstance(llm_confidence, (int, float)):
        score += max(0, (llm_confidence - 50)) * 0.3

    # Clamp
    score = max(0, min(100, int(score)))

    candidate["_smart_score"] = score
    candidate["_smart_flags"] = flags
    return candidate


def gate_candidates(
    candidates: List[Dict[str, Any]],
    intent: StructuredIntent,
    min_score: int = 25,
) -> List[Dict[str, Any]]:
    """
    Apply the post-extraction relevance gate.
    Candidates below min_score are removed entirely.
    Remaining are sorted by smart_score descending.

    Issue 1 Fix: Candidates flagged as 'wrong_industry' with no industry_family hits
    are hard-filtered OUT (never shown/analysed). 'Borderline' cases (mixed_industry)
    go into a lower-confidence bucket and are excluded from 'Analyse All' by default.

    Note: Candidates with a real (non-directory) domain get a lower effective
    threshold (min_score - 10) because a real official website is a strong
    signal of legitimacy even when the short description lacks keywords.
    """
    scored = [score_candidate_relevance(c, intent) for c in candidates]

    # Remove clearly irrelevant — lower threshold for candidates with real domains
    # Issue 1 Fix: Hard-drop 'wrong_industry' candidates entirely
    kept = []
    for c in scored:
        smart_score = c.get("_smart_score", 0)
        smart_flags = c.get("_smart_flags", [])
        has_real_domain = bool(str(c.get("domain") or "").strip())
        effective_min = max(10, min_score - 10) if has_real_domain else min_score

        # HARD GATE: If the only industry signal is a wrong-industry flag
        # and there are no matching industry hits, drop entirely
        if "wrong_industry" in smart_flags and smart_score < 30:
            continue  # Hard drop - saves tokens and time on Analyse All

        if smart_score >= effective_min:
            kept.append(c)

    # Sort: smart_score descending, then LLM confidence as tiebreaker
    kept.sort(key=lambda c: (-c.get("_smart_score", 0), -c.get("confidence", 0)))

    # Transfer smart_score into confidence for downstream use
    for c in kept:
        smart = c.pop("_smart_score", 50)
        smart_flags = c.pop("_smart_flags", [])
        # Blend smart_score with LLM confidence (smart_score gets 60% weight)
        old_conf = c.get("confidence", 50)
        c["confidence"] = max(10, min(100, int(smart * 0.6 + old_conf * 0.4)))

        # Mark borderline (mixed_industry) candidates so the UI can collapse them
        # and Analyse All can skip them by default
        if "mixed_industry" in smart_flags:
            c["industryFitLabel"] = "Borderline"
            c["skipBulkAnalyse"] = True
        elif "wrong_industry" in smart_flags:
            c["industryFitLabel"] = "Wrong"
            c["skipBulkAnalyse"] = True
        else:
            c["industryFitLabel"] = "Relevant"
            c["skipBulkAnalyse"] = False

        # Add relevance issue if flagged
        if smart_flags:
            existing_issue = c.get("relevanceIssue", "") or ""
            new_issue = "; ".join(smart_flags)
            if existing_issue:
                c["relevanceIssue"] = f"{existing_issue}; {new_issue}"
            else:
                c["relevanceIssue"] = new_issue

    return kept


# ---------------------------------------------------------------------------
# UTILITY: Adaptive chunk sizing for LLM extraction
# ---------------------------------------------------------------------------

def select_top_results_for_extraction(
    ranked_results: List[Dict[str, Any]],
    max_to_extract: int = 200,
) -> List[Dict[str, Any]]:
    """
    Instead of sending ALL search results to LLM for name extraction,
    send only the top-ranked ones.  This reduces LLM cost AND improves
    quality because the LLM doesn't have to wade through irrelevant results.
    """
    # Always include at least the top results
    if len(ranked_results) <= max_to_extract:
        return ranked_results

    # Include all results with relevance > 0.3, up to max
    above_threshold = [r for r in ranked_results if r.get("_relevance_score", 0) >= 0.25]
    if len(above_threshold) >= max_to_extract:
        return above_threshold[:max_to_extract]

    # Fill up to max with lower-scoring results
    return ranked_results[:max_to_extract]
